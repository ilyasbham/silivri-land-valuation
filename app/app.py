"""Streamlit web GIS: Silivri land-value decision support. Runs fully on local backend data (no external APIs)."""
import datetime as dt
import io
import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import features as F  # noqa: E402
from lv import gridmap as G  # noqa: E402
from lv import modeling as M  # noqa: E402

st.set_page_config(page_title="Silivri Land Value", page_icon="🗺️", layout="wide")
CENTER = [41.13, 28.16]
TEMPLATE_COLS = ["latitude", "longitude", "m2", "fiyat_tl", "imar_durumu", "ilan_tarihi"]
VALUE_CLASSES = ["underpriced", "fair", "overpriced"]
COLORS = {"underpriced": "green", "fair": "blue", "overpriced": "red"}


# ----------------------------------------------------------------- chrome shown on EVERY page
def chrome(page):
    st.markdown(f"### {C.PROJECT_TITLE}")
    members = " · ".join(f"{n} ({no})" for n, no in C.GROUP_MEMBERS)
    st.caption(f"**Course:** {C.COURSE}  |  **Group:** {members}  |  **Supervisor:** {C.SUPERVISOR}")
    st.warning(C.DISCLAIMER, icon="⚠️")
    st.subheader(page)


# ----------------------------------------------------------------- state / data
@st.cache_resource
def _load_static():
    G_, meta = G.load_grid()
    return G_, meta


def state():
    if "bundle" not in st.session_state:
        b = M.load_latest()
        st.session_state.bundle = b
        st.session_state.base = pd.read_csv(C.PUBLIC / "regression_dataset.csv")
        st.session_state.scored = pd.read_csv(C.OUTPUTS / "listings_scored.csv")
        st.session_state.history = [dict(version=b["version"], date=b["trained_at"], n=b["n_train"], model=b["name"],
                                         **{k: round(v, 3) for k, v in b["cv_metrics"].items() if k in ("R2", "RMSE_TL_m2")})]
    return st.session_state


def bundle():
    return state().bundle


def grid_df():
    g, meta = _load_static()
    return g, meta


def overlay_layer(arr, meta, name, cmap="turbo", vmin=None, vmax=None):
    png, bounds, (lo, hi) = G.render_overlay(arr, meta, cmap=cmap, vmin=vmin, vmax=vmax)
    import base64
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return folium.raster_layers.ImageOverlay(url, bounds=bounds, name=name, opacity=1, zindex=2), (lo, hi)


def base_map(basemap=False, zoom=11):
    m = folium.Map(location=CENTER, zoom_start=zoom, tiles="OpenStreetMap" if basemap else None, control_scale=True)
    if not basemap:
        folium.TileLayer(tiles="", attr="offline background", name="(no basemap)").add_to(m)
    return m


def legend_html(title, lo, hi, cmap="turbo", unit=""):
    import matplotlib
    cols = [matplotlib.colormaps[cmap](i / 5) for i in range(6)]
    css = ",".join("rgb(%d,%d,%d)" % tuple(int(255 * c) for c in col[:3]) for col in cols)
    return (f"<div style='font-size:12px'><b>{title}</b><div style='height:12px;background:linear-gradient(90deg,{css});"
            f"width:260px'></div><div style='width:260px;display:flex;justify-content:space-between'>"
            f"<span>{lo:,.0f}{unit}</span><span>{hi:,.0f}{unit}</span></div></div>")


def predict_one(lat, lon, m2, imar):
    x, y = F.lonlat_to_xy([lon], [lat])
    cls = C.IMAR_MAP.get(imar, "diger")
    return float(M.predict_points(bundle(), x, y, [m2], [cls])[0])


def nearest_listing_distance(lat, lon):
    x, y = F.lonlat_to_xy([lon], [lat])
    d = np.hypot(state().base.x.values - x[0], state().base.y.values - y[0])
    return float(d.min())


# ----------------------------------------------------------------- pages
def page_map():
    chrome("1 · Click the map or pick a listing → predicted value")
    st_ = state()
    b = bundle()
    c1, c2 = st.columns([3, 1])
    with c2:
        imar = st.selectbox("İmar durumu", C.IMAR_OPTIONS, index=C.IMAR_OPTIONS.index("İmarlı Konut"))
        m2 = st.number_input("Parcel m²", 50, 500000, C.REFERENCE_M2, step=50)
        basemap = st.checkbox("Online basemap (optional)", False)
        cls = st.radio("Map layer", ["konut", "tarla"], horizontal=True, format_func=lambda c: {"konut": "Zoned (konut)", "tarla": "Tarla"}[c])
        show_pts = st.checkbox("Show listing points", True)
    g, meta = grid_df()
    pred = G.predict_grid(b, g, imar_class=cls)
    arr = G.to_array(meta, g, pred)
    m = base_map(basemap)
    layer, (lo, hi) = overlay_layer(arr, meta, "Predicted TL/m²")
    layer.add_to(m)
    if show_pts:
        for r in st_.scored.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=3, color="black", weight=1, fill=True,
                                fill_opacity=0.9, tooltip=f"#{r.pid} · {r.imar_durumu} · {r.m2:,.0f} m² · {r.unit_tl_m2:,.0f} TL/m²").add_to(m)
    with c1:
        out = st_folium(m, height=560, use_container_width=True, returned_objects=["last_clicked"])
        st.markdown(legend_html(f"Predicted TL/m² ({cls}, {C.REFERENCE_M2} m² reference)", lo, hi, unit=""), unsafe_allow_html=True)
    with c2:
        clk = (out or {}).get("last_clicked")
        pid = st.selectbox("…or select a listing", [None] + st_.scored.pid.tolist())
        if pid:
            r = st_.scored[st_.scored.pid == pid].iloc[0]
            st.write(f"**Listing #{pid}** – {r.imar_durumu}, {r.m2:,.0f} m², asking {r.fiyat_tl:,.0f} TL ({r.unit_tl_m2:,.0f} TL/m²)")
            p = predict_one(r.latitude, r.longitude, r.m2, r.imar_durumu)
            st.metric("Predicted TL/m²", f"{p:,.0f}", f"{(r.unit_tl_m2 / p - 1) * 100:+.0f}% asking vs predicted")
        elif clk:
            p = predict_one(clk["lat"], clk["lng"], m2, imar)
            st.metric("Predicted TL/m²", f"{p:,.0f}")
            st.write(f"Total for {m2:,} m²: **{p * m2:,.0f} TL**")
            st.caption(f"{clk['lat']:.5f}, {clk['lng']:.5f} · nearest listing {nearest_listing_distance(clk['lat'], clk['lng']) / 1000:.1f} km away"
                       " (far from data = less reliable)")
        else:
            st.info("Click a location on the map.")


def page_fair():
    chrome("2 · Fair-price check")
    st_ = state()
    mode = st.radio("Input", ["Select a listing", "Enter manually"], horizontal=True)
    if mode == "Select a listing":
        pid = st.selectbox("Listing", st_.scored.pid.tolist())
        r = st_.scored[st_.scored.pid == pid].iloc[0]
        lat, lon, m2, imar, price = r.latitude, r.longitude, r.m2, r.imar_durumu, r.fiyat_tl
        st.write(f"{imar} · {m2:,.0f} m² · {price:,.0f} TL")
    else:
        c = st.columns(5)
        lat = c[0].number_input("Latitude", 40.9, 41.4, 41.12, format="%.5f")
        lon = c[1].number_input("Longitude", 27.8, 28.6, 28.15, format="%.5f")
        m2 = c[2].number_input("m²", 50.0, 500000.0, 1000.0)
        imar = c[3].selectbox("İmar", C.IMAR_OPTIONS)
        price = c[4].number_input("Asking price (TL)", 10000.0, 2e9, 5e6, step=100000.0)
    tol = st.slider("Fair band ±%", 5, 30, int(C.FAIR_TOLERANCE * 100)) / 100
    p = predict_one(lat, lon, m2, imar)
    ask = price / m2
    label = M.fair_label(np.array([ask]), np.array([p]), tol)[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Asking TL/m²", f"{ask:,.0f}")
    c2.metric("Predicted TL/m²", f"{p:,.0f}")
    c3.metric("Asking vs predicted", f"{(ask / p - 1) * 100:+.0f}%")
    {"underpriced": st.success, "fair": st.info, "overpriced": st.error}[label](f"**{label.upper()}** (band ±{tol:.0%}: {p * (1 - tol):,.0f} – {p * (1 + tol):,.0f} TL/m²)")
    err = state().bundle["cv_metrics"]["RMSE_log"]
    st.caption(f"Typical model error (spatial CV, log scale RMSE) ≈ {err:.2f} → roughly ×/÷ {np.exp(err):.1f}. Treat labels as a screening tool.")


def page_search():
    chrome("3 · Search best-value listings")
    s = state().scored.copy()
    c = st.columns(4)
    budget = c[0].number_input("Max budget (TL)", 0, 2_000_000_000, 10_000_000, step=500_000)
    lo, hi = c[1].slider("Area m²", 0, int(s.m2.max()), (0, 5000))
    imars = c[2].multiselect("İmar", sorted(s.imar_durumu.unique()), default=sorted(s.imar_durumu.unique()))
    topn = c[3].number_input("Show top N", 1, 200, 20)
    f = s[(s.fiyat_tl <= budget) & s.m2.between(lo, hi) & s.imar_durumu.isin(imars)].sort_values("ratio").head(int(topn))
    st.write(f"{len(f)} best-value options (lowest asking / predicted ratio; predictions are out-of-fold)")
    m = base_map()
    for r in f.itertuples():
        folium.Marker([r.latitude, r.longitude], icon=folium.Icon(color=COLORS[r.label]),
                      tooltip=f"#{r.pid} {r.imar_durumu} {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL · ratio {r.ratio:.2f}").add_to(m)
    st_folium(m, height=450, use_container_width=True, returned_objects=[])
    st.dataframe(f[["pid", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_oof", "ratio", "label"]].round(2), hide_index=True)


def page_filter():
    chrome("4 · Filter & visualise by imar and value class")
    s = state().scored
    c = st.columns(2)
    imars = c[0].multiselect("İmar durumu", sorted(s.imar_durumu.unique()), default=sorted(s.imar_durumu.unique()))
    classes = c[1].multiselect("Value class", VALUE_CLASSES, default=VALUE_CLASSES)
    f = s[s.imar_durumu.isin(imars) & s.label.isin(classes)]
    m = base_map()
    for r in f.itertuples():
        folium.CircleMarker([r.latitude, r.longitude], radius=5, color=COLORS[r.label], fill=True, fill_opacity=0.8,
                            tooltip=f"#{r.pid} {r.imar_durumu} · asking {r.unit_tl_m2:,.0f} vs predicted {r.pred_oof:,.0f} TL/m² ({r.label})").add_to(m)
    st_folium(m, height=450, use_container_width=True, returned_objects=[])
    st.write("Green = underpriced, blue = fair, red = overpriced (vs out-of-fold prediction).")
    a, b_ = st.columns(2)
    a.bar_chart(f.label.value_counts())
    b_.dataframe(f.groupby("imar_durumu").agg(n=("pid", "count"), median_ask=("unit_tl_m2", "median"), median_pred=("pred_oof", "median")).round(0))


def page_scenario():
    chrome("5 · Scenarios: rezoning, new metro station / park")
    b = bundle()
    g, meta = grid_df()
    c1, c2 = st.columns([1, 3])
    with c1:
        base_cls = st.radio("Baseline use", ["tarla", "konut"], index=0)
        new_cls = st.radio("Scenario use (rezoning)", ["tarla", "konut"], index=1 if base_cls == "tarla" else 0)
        add_station = st.checkbox("Add new metro/transit station", False)
        add_park = st.checkbox("Add new park", False)
        lat = st.number_input("Scenario lat", 40.9, 41.4, 41.09, format="%.5f")
        lon = st.number_input("Scenario lon", 27.8, 28.6, 28.20, format="%.5f")
        radius = st.slider("Impact window (km)", 1, 10, 4)
        st.caption("Station/park changes need the OSM layers (dist_transit / dist_park) to be in the model.")
    sx, sy = F.lonlat_to_xy([lon], [lat])
    inwin = np.hypot(g.x - sx[0], g.y - sy[0]) <= radius * 1000
    ov = {}
    notes = []
    if add_station:
        if "dist_transit" in b["features"]:
            ov["dist_transit"] = np.minimum(g["dist_transit"], np.hypot(g.x - sx[0], g.y - sy[0]))
        else:
            notes.append("dist_transit is not a model feature yet → station scenario has no effect.")
    if add_park:
        if "dist_park" in b["features"]:
            ov["dist_park"] = np.minimum(g["dist_park"], np.hypot(g.x - sx[0], g.y - sy[0]))
        else:
            notes.append("dist_park is not a model feature yet → park scenario has no effect.")
    p0 = G.predict_grid(b, g, imar_class=base_cls)
    p1 = G.predict_grid(b, g, imar_class=new_cls, overrides={k: v for k, v in ov.items()})
    delta = np.where(inwin, 100 * (p1 / p0 - 1), np.nan)
    with c2:
        m = base_map(zoom=11)
        layer, _ = overlay_layer(G.to_array(meta, g, delta), meta, "Change %", cmap="RdBu_r", vmin=-50, vmax=50)
        layer.add_to(m)
        folium.Marker([lat, lon], tooltip="Scenario location").add_to(m)
        st_folium(m, height=480, use_container_width=True, returned_objects=[])
        st.markdown(legend_html("Change in predicted TL/m² (%)", -50, 50, cmap="RdBu_r", unit="%"), unsafe_allow_html=True)
    for n in notes:
        st.warning(n)
    d = delta[inwin.values]
    st.write(f"Within {radius} km: mean change **{np.nanmean(d):+.1f}%**, median {np.nanmedian(d):+.1f}%; "
             f"median value {np.median(p0[inwin]):,.0f} → {np.median(p1[inwin]):,.0f} TL/m².")
    st.caption("Emsal/gabari scenarios are disabled while the training data has no KAKS/Gabari values; rezoning (imar class) is the supported planning scenario.")


def page_index():
    chrome("6 · Land price index map (study-area median = 100)")
    b = bundle()
    g, meta = grid_df()
    c1, c2 = st.columns([3, 1])
    cls = c2.radio("Land use", ["konut", "tarla"], format_func=lambda c: {"konut": "Zoned (konut)", "tarla": "Tarla"}[c])
    basemap = c2.checkbox("Online basemap (optional)", False)
    pred = G.predict_grid(b, g, imar_class=cls)
    idx = 100 * pred / np.median(pred)
    m = base_map(basemap)
    layer, (lo, hi) = overlay_layer(G.to_array(meta, g, idx), meta, "Price index", vmin=50, vmax=200)
    layer.add_to(m)
    with c1:
        st_folium(m, height=560, use_container_width=True, returned_objects=[])
        st.markdown(legend_html("Price index (median = 100)", 50, 200, unit=""), unsafe_allow_html=True)
    # 2 km grid-cell table
    blk = (g.x // 2000).astype(int).astype(str) + "_" + (g.y // 2000).astype(int).astype(str)
    t = pd.DataFrame({"cell": blk, "index": idx}).groupby("cell")["index"].median().round(0).sort_values(ascending=False)
    c2.write("Top 2×2 km cells (index)")
    c2.dataframe(t.head(15))


def page_upload():
    chrome("7 · Upload new listings / features")
    tmpl = pd.DataFrame([[41.10, 28.20, 1000, 4_000_000, "Tarla", "2026-12-01"]], columns=TEMPLATE_COLS)
    st.download_button("Download CSV template", tmpl.to_csv(index=False), "listings_template.csv")
    up = st.file_uploader("New listings (CSV or GeoJSON). Columns: " + ", ".join(TEMPLATE_COLS), type=["csv", "geojson", "json"])
    if up:
        try:
            if up.name.endswith("csv"):
                df = pd.read_csv(up)
            else:
                import geopandas as gpd
                gdf = gpd.read_file(up)
                df = pd.DataFrame(gdf.drop(columns="geometry"))
                df["longitude"], df["latitude"] = gdf.geometry.x, gdf.geometry.y
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return
        errs = validate_listings(df)
        if errs:
            st.error("Validation failed:")
            for e in errs:
                st.write("• " + e)
            return
        df = df.copy()
        df["imar_class"] = F.imar_to_class(df.imar_durumu).values
        df["x"], df["y"] = F.lonlat_to_xy(df.longitude, df.latitude)
        df["unit_tl_m2"] = df.fiyat_tl / df.m2
        st.success(f"{len(df)} valid rows. Go to '8 · Retrain model' to use them.")
        st.session_state["upload"] = df
        st.dataframe(df.head(20))
    st.caption("Feature layers (rasters/vectors) are stored in the backend; new rows get their features computed locally from them.")


def validate_listings(df):
    e = []
    miss = [c for c in TEMPLATE_COLS if c not in df.columns]
    if miss:
        return [f"Missing columns: {', '.join(miss)} (expected {', '.join(TEMPLATE_COLS)})"]
    for c in ["latitude", "longitude", "m2", "fiyat_tl"]:
        bad = pd.to_numeric(df[c], errors="coerce").isna()
        if bad.any():
            e.append(f"Column '{c}' has non-numeric/empty values in rows {list(df.index[bad][:10] + 2)} (CSV line numbers)")
    if e:
        return e
    b = C.BBOX
    out = ~(df.longitude.between(b[0], b[2]) & df.latitude.between(b[1], b[3]))
    if out.any():
        e.append(f"Coordinates outside the Silivri study area (lon {b[0]}–{b[2]}, lat {b[1]}–{b[3]}) in rows {list(df.index[out][:10] + 2)}")
    if (df.m2 <= 0).any() or (df.fiyat_tl <= 0).any():
        e.append("m2 and fiyat_tl must be > 0")
    bad_imar = ~df.imar_durumu.isin(C.IMAR_OPTIONS)
    if bad_imar.any():
        e.append(f"Unknown imar_durumu values: {sorted(df.imar_durumu[bad_imar].unique())[:5]}. Allowed: {C.IMAR_OPTIONS}")
    if (df.fiyat_tl / df.m2 < C.MIN_UNIT_PRICE).any():
        e.append(f"Unit price below {C.MIN_UNIT_PRICE} TL/m² (likely data-entry error)")
    return e


def page_retrain():
    chrome("8 · Update (retrain) the model")
    st_ = state()
    up = st.session_state.get("upload")
    b = st_.bundle
    st.write(f"Current model: **v{b['version']}** · {b['name']} · trained {b['trained_at']} · n={b['n_train']} · "
             f"spatial-CV R² {b['cv_metrics']['R2']:.3f}, RMSE {b['cv_metrics']['RMSE_TL_m2']:,.0f} TL/m²")
    if up is None:
        st.info("Upload new listings on page 7 first.")
    elif st.button("Retrain with uploaded data", type="primary"):
        with st.spinner("Computing features, retraining, re-predicting…"):
            FM = F.feature_matrix(up.x, up.y, up.m2, up.imar_class).drop(columns=["x", "y"])
            new = pd.concat([up.reset_index(drop=True), FM], axis=1)
            new["pid"] = 0
            comb = pd.concat([st_.base, new[[c for c in st_.base.columns if c in new.columns]]], ignore_index=True)
            nb = M.fit_bundle(comb, b["name"], b["params"], feats=b["features"])
            M.save_bundle(nb)
            sc = comb[["pid", "x", "y", "imar_durumu", "imar_class", "m2", "fiyat_tl", "unit_tl_m2"]].copy()
            sc["latitude"], sc["longitude"] = F.xy_to_lonlat(sc.x, sc.y)[1], F.xy_to_lonlat(sc.x, sc.y)[0]
            sc["pred_oof"] = nb["oof_pred_tl"]
            sc["ratio"] = sc.unit_tl_m2 / sc.pred_oof
            sc["label"] = M.fair_label(sc.unit_tl_m2.values, sc.pred_oof.values)
            sc["pid"] = range(1, len(sc) + 1)
            g, meta = grid_df()
            before = G.predict_grid(b, g, "konut")
            after = G.predict_grid(nb, g, "konut")
            st_.bundle, st_.base, st_.scored = nb, comb, sc
            st_.history.append(dict(version=nb["version"], date=nb["trained_at"], n=nb["n_train"], model=nb["name"],
                                    **{k: round(v, 3) for k, v in nb["cv_metrics"].items() if k in ("R2", "RMSE_TL_m2")}))
            st_["last_update"] = (before, after)
        st.success(f"Model updated to v{nb['version']} ({nb['trained_at']}).")
    lu = st_.get("last_update")
    if lu:
        g, meta = grid_df()
        before, after = lu
        c = st.columns(2)
        for col, arr, t in [(c[0], before, "Before"), (c[1], after, "After")]:
            m = base_map(zoom=10)
            layer, (lo, hi) = overlay_layer(G.to_array(meta, g, arr), meta, t, vmin=np.percentile(before, 2), vmax=np.percentile(before, 98))
            layer.add_to(m)
            col.write(f"**{t}** (konut, TL/m²)")
            with col:
                st_folium(m, height=350, use_container_width=True, returned_objects=[], key=t)
        st.write(f"Median index shift: {100 * (np.median(after) / np.median(before) - 1):+.1f}% · "
                 f"mean absolute cell change {np.mean(np.abs(after / before - 1)) * 100:.1f}%")
    st.write("**Model history**")
    st.dataframe(pd.DataFrame(st_.history), hide_index=True)


def page_download():
    chrome("9 · Download valuation results")
    st_ = state()
    b = st_.bundle
    s = st_.scored.copy()
    s["model_version"] = b["version"]
    s["model_date"] = b["trained_at"]
    st.download_button("Scored listings (CSV)", s.to_csv(index=False), f"listings_scored_v{b['version']}.csv")
    g, meta = grid_df()
    out = g[["x", "y"]].copy()
    out["lon"], out["lat"] = F.xy_to_lonlat(out.x, out.y)
    for cls in ["tarla", "konut"]:
        out[f"pred_tl_m2_{cls}"] = G.predict_grid(b, g, cls).round(0)
        out[f"index_{cls}"] = (100 * out[f"pred_tl_m2_{cls}"] / out[f"pred_tl_m2_{cls}"].median()).round(1)
    st.download_button("Grid predictions + price index (CSV)", out.to_csv(index=False), f"grid_predictions_v{b['version']}.csv")
    st.caption(f"Model v{b['version']} · {b['name']} · {b['trained_at']} · {C.DISCLAIMER}")


PAGES = {"1 · Map & predict": page_map, "2 · Fair-price check": page_fair, "3 · Search best value": page_search,
         "4 · Filter listings": page_filter, "5 · Scenarios": page_scenario, "6 · Price index map": page_index,
         "7 · Upload data": page_upload, "8 · Retrain model": page_retrain, "9 · Download": page_download}
sel = st.sidebar.radio("Pages", list(PAGES))
st.sidebar.caption(f"Supervisor: {C.SUPERVISOR}")
PAGES[sel]()
st.divider()
st.caption(f"{C.PROJECT_TITLE} · {C.COURSE} · Supervisor: {C.SUPERVISOR} · {C.DISCLAIMER}")
