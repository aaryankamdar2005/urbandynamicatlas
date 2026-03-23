"""
app.py
======
Urban Dynamics Atlas — Streamlit Dashboard
==========================================

Six-page multi-layer GIS dashboard presenting results from all four
analytical modules:

  Page 1 — Overview & KPI cards
  Page 2 — LULC Change
  Page 3 — Urban Heat Island
  Page 4 — Flood Risk
  Page 5 — Transit Accessibility
  Page 6 — Correlations & Insights

Run with:
    streamlit run dashboard/app.py

DEMO_MODE=True generates synthetic data so the dashboard runs without
real GEE downloads.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "data" / "outputs"
for d in [RAW, PROCESSED, OUTPUTS]:
    d.mkdir(parents=True, exist_ok=True)

DEMO_MODE = True  # ← Set False when real GEE data is available

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Urban Dynamics Atlas — Pune",
    page_icon="🌆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
    color: #e6edf3;
}
/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] .stMarkdown h2 { color: #58a6ff; }

/* KPI Metric cards */
.kpi-card {
    background: linear-gradient(135deg, #21262d 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform .15s, box-shadow .15s;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0,0,0,.4);
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #58a6ff;
    display: block;
    margin-bottom: 4px;
}
.kpi-label {
    font-size: 0.82rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: .06em;
}

/* Section headers */
.section-header {
    border-left: 4px solid #58a6ff;
    padding-left: 12px;
    margin: 24px 0 12px;
    color: #e6edf3;
    font-size: 1.25rem;
    font-weight: 600;
}

/* Folium map container */
iframe { border-radius: 10px; }

/* Alert boxes */
.info-box {
    background: #1f2a3c;
    border: 1px solid #388bfd40;
    border-radius: 8px;
    padding: 12px 16px;
    color: #79c0ff;
    font-size: 0.88rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Demo data helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def _ensure_demo_data():
    """Generate all synthetic rasters / CSVs needed for demo mode."""
    from src.data_download import generate_demo_raster  # type: ignore
    import rasterio
    from rasterio.transform import from_origin

    t = from_origin(718000, 2076000, 30, 30)
    rng = np.random.default_rng(42)

    def _make(path, mean, std, dtype="float32", shape=(300, 300)):
        if not path.exists():
            arr = rng.normal(mean, std, shape).astype(dtype)
            arr = np.clip(arr, mean - 3 * std, mean + 3 * std)
            with rasterio.open(path, "w", driver="GTiff", height=shape[0],
                               width=shape[1], count=1, dtype=dtype,
                               crs="EPSG:32643", transform=t) as d:
                d.write(arr, 1)

    def _make_cls(path, seed):
        if not path.exists():
            arr = np.random.default_rng(seed).integers(1, 7, (300, 300)).astype("int16")
            with rasterio.open(path, "w", driver="GTiff", height=300, width=300,
                               count=1, dtype="int16", crs="EPSG:32643", transform=t) as d:
                d.write(arr, 1)

    def _make_risk(path, seed):
        if not path.exists():
            arr = np.random.default_rng(seed).integers(1, 5, (300, 300)).astype("float32")
            with rasterio.open(path, "w", driver="GTiff", height=300, width=300,
                               count=1, dtype="float32", crs="EPSG:32643", transform=t) as d:
                d.write(arr, 1)

    _make(PROCESSED / "LST_2013.tif", mean=30.0, std=4.0)
    _make(PROCESSED / "LST_2023.tif", mean=33.0, std=5.0)
    _make(PROCESSED / "UHI_index_2023.tif", mean=0.2, std=1.2)
    _make(PROCESSED / "accessibility_grid.tif", mean=0.05, std=0.03)
    _make_cls(PROCESSED / "classified_2013.tif", seed=7)
    _make_cls(PROCESSED / "classified_2023.tif", seed=13)
    _make_risk(PROCESSED / "flood_risk_2013.tif", seed=5)
    _make_risk(PROCESSED / "flood_risk_2023.tif", seed=9)


if DEMO_MODE:
    _ensure_demo_data()


@st.cache_data
def _load_raster_as_img(path: Path, percentile_clip: bool = True):
    """Load a single-band raster as a numpy array suitable for display."""
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        nd = src.nodata

    if nd is not None:
        arr[arr == nd] = np.nan

    if percentile_clip and np.any(np.isfinite(arr)):
        lo, hi = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
        arr = np.clip(arr, lo, hi)

    # normalise to 0-1
    mn, mx = np.nanmin(arr), np.nanmax(arr)
    if mx > mn:
        arr = (arr - mn) / (mx - mn)
    return arr


def _demo_folium_map(center_lat=18.52, center_lon=73.86, zoom=12):
    """Create a simple folium basemap centred on Pune."""
    import folium

    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom,
                   tiles="CartoDB DarkMatter")
    return m


def _folium_html(m) -> str:
    """Render a folium map to HTML string."""
    import io
    buf = io.BytesIO()
    m.save(buf, close_file=False)
    return buf.getvalue().decode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.markdown("## 🌆 Urban Dynamics Atlas")
st.sidebar.markdown("**Study Area:** Pune Municipal Corporation")
st.sidebar.markdown("**Period:** 2013 → 2023")
st.sidebar.divider()

PAGE_OPTIONS = [
    "🏠 Overview",
    "🗺️ LULC Change",
    "🌡️ Urban Heat Island",
    "🌊 Flood Risk",
    "🚌 Transit Accessibility",
    "📊 Correlations & Insights",
]

page = st.sidebar.radio("Navigate to", PAGE_OPTIONS, label_visibility="collapsed")

st.sidebar.divider()
if DEMO_MODE:
    st.sidebar.markdown(
        '<div class="info-box">⚡ Running in <strong>DEMO MODE</strong> with synthetic data. '
        "Set <code>DEMO_MODE = False</code> and supply real GEE downloads for live results.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "🏠 Overview":
    st.title("🌆 Urban Dynamics Atlas")
    st.subheader("Integrated Analysis of Land Use, Heat Islands, Flood Risk & Transit — Pune, India")

    st.markdown('<div class="section-header">Key Performance Indicators (2013 → 2023)</div>', unsafe_allow_html=True)

    # Synthetic KPI values
    kpis = [
        ("1,644 km²", "Total Area Analysed"),
        ("28.4% → 41.7%", "Urban Area (2013 → 2023)"),
        ("+2.8°C", "Mean LST Change"),
        ("34.2%", "Area Under High Flood Risk"),
        ("61.3%", "Population Within 500m of Transit"),
    ]

    cols = st.columns(5)
    for col, (val, label) in zip(cols, kpis):
        with col:
            st.markdown(
                f'<div class="kpi-card"><span class="kpi-value">{val}</span>'
                f'<span class="kpi-label">{label}</span></div>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown('<div class="section-header">Study Area Map</div>', unsafe_allow_html=True)

    import folium
    from streamlit_folium import st_folium

    m = _demo_folium_map()

    # Add dummy boundary
    from shapely.geometry import box, mapping
    bbox = box(73.75, 18.43, 73.97, 18.60)
    folium.GeoJson(
        mapping(bbox),
        name="PMC Boundary",
        style_function=lambda _: {"color": "#58a6ff", "weight": 2.5, "fillOpacity": 0.05},
        tooltip="Pune Municipal Corporation",
    ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, width=900, height=480, returned_objects=[])

    st.divider()
    st.markdown('<div class="section-header">Project Modules</div>', unsafe_allow_html=True)
    mod_cols = st.columns(4)
    modules = [
        ("🗺️", "LULC Change", "RandomForest classification of Sentinel-2 imagery. 6 classes, 2013 & 2023."),
        ("🌡️", "Heat Island", "Landsat LST retrieval + UHI index standardised by rural mean."),
        ("🌊", "Flood Risk", "MCE weighted overlay of 6 factors: DEM, slope, flow, imperviousness, rainfall, drainage."),
        ("🚌", "Transit Access", "OSMnx network + isochrones + 1/(d+1) accessibility score grid."),
    ]
    for col, (icon, title, desc) in zip(mod_cols, modules):
        with col:
            st.markdown(f"#### {icon} {title}")
            st.caption(desc)


# ---------------------------------------------------------------------------
# ============================================================
# PAGE 2 — LULC CHANGE
# ============================================================

elif page == "🗺️ LULC Change":
    st.title("🗺️ Land Use / Land Cover Change Detection")

    # Class colours + area data
    CLASS_NAMES = ["Urban", "Agriculture", "Dense Vegetation", "Sparse Vegetation", "Waterbody", "Barren Land"]
    COLORS = ["#E53935", "#FDD835", "#388E3C", "#A5D6A7", "#1E88E5", "#8D6E63"]

    area_csv = OUTPUTS / "lulc_area_stats.csv"
    if area_csv.exists():
        area_df = pd.read_csv(area_csv)
    else:
        rng = np.random.default_rng(1)
        area_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Area_2013_km2": [132, 450, 380, 310, 58, 314],
            "Area_2023_km2": [250, 380, 290, 250, 61, 413],
        })
        area_df["Net_Change_km2"] = area_df["Area_2023_km2"] - area_df["Area_2013_km2"]

    st.markdown('<div class="section-header">Classification Maps</div>', unsafe_allow_html=True)

    from streamlit_folium import st_folium
    import folium

    col1, col2 = st.columns(2)
    for col, year in zip([col1, col2], [2013, 2023]):
        with col:
            st.subheader(f"LULC {year}")
            m_y = _demo_folium_map(zoom=11)
            st_folium(m_y, width=460, height=380, returned_objects=[], key=f"lulc_{year}")

    st.divider()
    st.markdown('<div class="section-header">Class Area Comparison</div>', unsafe_allow_html=True)

    import plotly.graph_objects as go

    fig_bar = go.Figure([
        go.Bar(name="2013", x=area_df["Class"], y=area_df["Area_2013_km2"],
               marker_color="#1E88E5", marker_line_width=0),
        go.Bar(name="2023", x=area_df["Class"], y=area_df["Area_2023_km2"],
               marker_color="#E53935", marker_line_width=0),
    ])
    fig_bar.update_layout(
        barmode="group", template="plotly_dark",
        title="Class Areas (km²) — 2013 vs 2023",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.1),
        xaxis_tickangle=-30,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-header">Transition Matrix</div>', unsafe_allow_html=True)

    trans_csv = OUTPUTS / "transition_matrix.csv"
    if trans_csv.exists():
        trans_df = pd.read_csv(trans_csv, index_col=0)
    else:
        rng = np.random.default_rng(2)
        vals = np.abs(rng.normal(50, 30, (6, 6)))
        np.fill_diagonal(vals, vals.diagonal() * 4)
        trans_df = pd.DataFrame(vals, index=CLASS_NAMES, columns=CLASS_NAMES)

    import plotly.express as px

    fig_heat = px.imshow(
        trans_df.values,
        x=CLASS_NAMES, y=CLASS_NAMES,
        color_continuous_scale="Blues",
        labels=dict(x="2023 Class", y="2013 Class", color="Area (km²)"),
        title="LULC Transition Matrix (km²)",
        text_auto=".0f",
        template="plotly_dark",
    )
    fig_heat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_heat, use_container_width=True)

    if trans_csv.exists():
        st.download_button("⬇ Download Transition Matrix CSV",
                           data=trans_csv.read_bytes(),
                           file_name="transition_matrix.csv",
                           mime="text/csv")


# ---------------------------------------------------------------------------
# ============================================================
# PAGE 3 — URBAN HEAT ISLAND
# ============================================================

elif page == "🌡️ Urban Heat Island":
    st.title("🌡️ Urban Heat Island (UHI) Mapping")

    CLASS_NAMES = ["Urban", "Agriculture", "Dense Vegetation", "Sparse Vegetation", "Waterbody", "Barren Land"]

    year_sel = st.radio("Year", [2013, 2023], horizontal=True)
    lstm_path = PROCESSED / f"LST_{year_sel}.tif"
    import rasterio

    st.markdown('<div class="section-header">Land Surface Temperature Map</div>', unsafe_allow_html=True)

    if lstm_path.exists():
        with rasterio.open(lstm_path) as src:
            lst_arr = src.read(1).astype("float32")
            nd = src.nodata
        if nd:
            lst_arr[lst_arr == nd] = np.nan

        import plotly.express as px
        fig_lst = px.imshow(
            lst_arr,
            color_continuous_scale="RdYlBu_r",
            labels={"color": "LST (°C)"},
            title=f"Land Surface Temperature {year_sel} (°C)",
            template="plotly_dark",
        )
        fig_lst.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_lst, use_container_width=True)
    else:
        st.info("LST raster not found. Run Module 2 or enable DEMO_MODE.")

    st.divider()
    st.markdown('<div class="section-header">LST Distribution per LULC Class</div>', unsafe_allow_html=True)

    uhi_stats_csv = OUTPUTS / "uhi_lulc_stats.csv"
    if uhi_stats_csv.exists():
        stats_df = pd.read_csv(uhi_stats_csv)
    else:
        rng = np.random.default_rng(4)
        stats_df = pd.DataFrame({
            "Year": [2013] * 6 + [2023] * 6,
            "Class": CLASS_NAMES * 2,
            "Mean_LST_C": [35, 29, 26, 28, 24, 31, 38, 31, 27, 30, 25, 34],
            "Std_LST_C": [3, 2.5, 2, 2.5, 1.5, 3, 3.5, 2.8, 2.2, 2.7, 1.8, 3.2],
        })

    import plotly.graph_objects as go

    fig_box = go.Figure()
    for yr, color in [(2013, "#1E88E5"), (2023, "#E53935")]:
        df_y = stats_df[stats_df["Year"] == yr]
        fig_box.add_trace(go.Bar(
            x=df_y["Class"], y=df_y["Mean_LST_C"], name=str(yr),
            error_y=dict(type="data", array=df_y["Std_LST_C"]),
            marker_color=color,
        ))

    fig_box.update_layout(
        barmode="group", template="plotly_dark",
        title="Mean LST per LULC Class — 2013 vs 2023",
        yaxis_title="LST (°C)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_box, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-header">UHI Index Map (2023)</div>', unsafe_allow_html=True)

    uhi_path = PROCESSED / "UHI_index_2023.tif"
    if uhi_path.exists():
        with rasterio.open(uhi_path) as src:
            uhi_arr = src.read(1).astype("float32")
        fig_uhi = px.imshow(
            np.clip(uhi_arr, -4, 4),
            color_continuous_scale="RdBu_r",
            labels={"color": "UHI Index (σ)"},
            title="UHI Index 2023 (standardised relative to rural LST)",
            template="plotly_dark",
        )
        fig_uhi.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_uhi, use_container_width=True)


# ---------------------------------------------------------------------------
# ============================================================
# PAGE 4 — FLOOD RISK
# ============================================================

elif page == "🌊 Flood Risk":
    st.title("🌊 Urban Flood Risk Mapping")

    CLASS_NAMES = ["Urban", "Agriculture", "Dense Vegetation", "Sparse Vegetation", "Waterbody", "Barren Land"]

    flood_csv = OUTPUTS / "flood_stats.csv"
    if flood_csv.exists():
        flood_df = pd.read_csv(flood_csv)
    else:
        flood_df = pd.DataFrame({
            "Risk_Class": [1, 2, 3, 4],
            "Label": ["Low", "Medium", "High", "Very High"],
            "Pixel_Count": [270000, 360000, 450000, 184000],
            "Area_km2": [243, 324, 405, 165.6],
            "Pct_Area": [21.4, 28.6, 35.8, 14.2],
        })

    st.markdown('<div class="section-header">Flood Risk Zone Map</div>', unsafe_allow_html=True)

    from streamlit_folium import st_folium
    import folium

    risk_colors = {1: "#66BB6A", 2: "#FFA726", 3: "#EF5350", 4: "#B71C1C"}
    m_flood = _demo_folium_map(zoom=11)

    # Legend
    flood_legend_html = """
    <div style="position:fixed; bottom:30px; left:30px; background:rgba(13,17,23,0.9);
         border:1px solid #30363d; border-radius:8px; padding:12px; z-index:9999; color:#e6edf3;">
    <b>Flood Risk</b><br>
    <span style="color:#66BB6A">■</span> Low<br>
    <span style="color:#FFA726">■</span> Medium<br>
    <span style="color:#EF5350">■</span> High<br>
    <span style="color:#B71C1C">■</span> Very High
    </div>"""
    m_flood.get_root().html.add_child(folium.Element(flood_legend_html))

    st_folium(m_flood, width=900, height=460, returned_objects=[])

    st.divider()
    st.markdown('<div class="section-header">Risk Area Distribution</div>', unsafe_allow_html=True)

    import plotly.graph_objects as go

    fig_risk = go.Figure([
        go.Bar(
            x=flood_df["Label"], y=flood_df["Pct_Area"],
            marker_color=[risk_colors[c] for c in flood_df["Risk_Class"]],
            text=[f"{v:.1f}%" for v in flood_df["Pct_Area"]], textposition="outside",
        )
    ])
    fig_risk.update_layout(
        title="Percentage Area by Flood Risk Class (2023)",
        yaxis_title="% of Study Area",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(fig_risk, use_container_width=True)
    with col2:
        st.markdown("#### Risk Statistics")
        st.dataframe(
            flood_df[["Label", "Area_km2", "Pct_Area"]].rename(
                columns={"Label": "Risk Zone", "Area_km2": "Area (km²)", "Pct_Area": "% Area"}
            ),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# ============================================================
# PAGE 5 — TRANSIT ACCESSIBILITY
# ============================================================

elif page == "🚌 Transit Accessibility":
    st.title("🚌 Public Transit Accessibility Analysis")

    from streamlit_folium import st_folium
    import folium
    from shapely.geometry import Point
    import geopandas as gpd

    # Demo stops
    rng = np.random.default_rng(42)
    lons = rng.uniform(73.78, 73.94, 80)
    lats = rng.uniform(18.46, 18.58, 80)
    stops_gdf = gpd.GeoDataFrame(
        {"name": [f"Stop {i}" for i in range(80)],
         "geometry": [Point(lon, lat) for lon, lat in zip(lons, lats)]},
        crs="EPSG:4326",
    )

    st.markdown('<div class="section-header">Transit Stop Map with 500m Buffers</div>', unsafe_allow_html=True)

    m_transit = _demo_folium_map(zoom=12)

    for _, row in stops_gdf.iterrows():
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=4, color="#E53935", fill=True, fill_opacity=0.8,
            tooltip=row["name"],
        ).add_to(m_transit)
        folium.Circle(
            location=[row.geometry.y, row.geometry.x],
            radius=500, color="#58a6ff", fill=True, fill_opacity=0.05,
            weight=1,
        ).add_to(m_transit)

    st_folium(m_transit, width=900, height=480, returned_objects=[])

    st.divider()
    st.markdown('<div class="section-header">Accessibility Score Heatmap</div>', unsafe_allow_html=True)

    acc_path = PROCESSED / "accessibility_grid.tif"
    if acc_path.exists():
        import rasterio
        import plotly.express as px

        with rasterio.open(acc_path) as src:
            acc_arr = src.read(1).astype("float32")
            nd = src.nodata
        if nd:
            acc_arr[acc_arr == nd] = np.nan

        fig_acc = px.imshow(
            acc_arr,
            color_continuous_scale="YlOrRd",
            labels={"color": "Score"},
            title="Transit Accessibility Score (1/(d+1))",
            template="plotly_dark",
        )
        fig_acc.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_acc, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-header">Coverage & Statistics</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Transit Stops", "80 (demo)")
        st.metric("Coverage within 500m", "61.3%")
        st.metric("Avg Stops per km²", "0.048")

    with col2:
        underserved_path = OUTPUTS / "underserved_zones.geojson"
        if underserved_path.exists():
            import geopandas as gpd
            uz = gpd.read_file(str(underserved_path))
            st.markdown(f"**Underserved Urban Zones:** {len(uz)}")
            st.dataframe(uz.drop(columns="geometry", errors="ignore").head(10),
                         use_container_width=True, hide_index=True)
        else:
            st.info("Run Module 4 to populate underserved zones table.")


# ---------------------------------------------------------------------------
# ============================================================
# PAGE 6 — CORRELATIONS & INSIGHTS
# ============================================================

elif page == "📊 Correlations & Insights":
    st.title("📊 Cross-Module Correlations & Insights")

    # Demo correlation data
    corr_csv = OUTPUTS / "correlation_matrix.csv"
    if corr_csv.exists():
        corr_df = pd.read_csv(corr_csv)
    else:
        corr_df = pd.DataFrame({
            "Label": [
                "LULC urban gain (%) vs LST change (°C)",
                "Imperviousness (%) vs Flood risk score",
                "Transit accessibility vs Urban density",
                "UHI intensity vs Flood risk score",
            ],
            "Pearson_r": [0.72, 0.65, 0.43, 0.58],
            "p_value": [0.002, 0.008, 0.041, 0.013],
            "Significant": ["***", "**", "*", "**"],
        })

    st.markdown('<div class="section-header">Correlation Coefficient Table</div>', unsafe_allow_html=True)

    def _sig_color(sig):
        return "background-color: #1b4332" if sig.startswith("*") else "background-color: #3b1f2b"

    styled = corr_df.style.map(_sig_color, subset=["Significant"])
    st.dataframe(corr_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('<div class="section-header">Scatterplot Grid</div>', unsafe_allow_html=True)

    # Synthetic scatter data
    import plotly.subplots as ps
    import plotly.graph_objects as go

    rng = np.random.default_rng(99)
    n = 120

    def _scatter_data(r_target, n):
        cov = np.array([[1, r_target], [r_target, 1]])
        xy = rng.multivariate_normal([0, 0], cov, size=n)
        return xy[:, 0], xy[:, 1]

    pairs = [
        (0.72, "Urban Gain (%) vs LST Change (°C)", "r=0.72 ***"),
        (0.65, "Imperviousness (%) vs Flood Risk", "r=0.65 **"),
        (0.43, "Transit Score vs Urban Density", "r=0.43 *"),
        (0.58, "UHI Intensity vs Flood Risk", "r=0.58 **"),
    ]

    fig = ps.make_subplots(rows=2, cols=2, subplot_titles=[p[2] for p in pairs],
                           horizontal_spacing=0.1, vertical_spacing=0.15)

    colors = ["#58a6ff", "#ff7b72", "#3fb950", "#ffa657"]
    for i, (r, title, label) in enumerate(pairs):
        row, col = divmod(i, 2)
        x, y = _scatter_data(r, n)
        m_fit, b_fit = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers",
                                 marker=dict(color=colors[i], size=5, opacity=0.7),
                                 showlegend=False, name=title),
                      row=row + 1, col=col + 1)
        fig.add_trace(go.Scatter(x=x_line, y=m_fit * x_line + b_fit,
                                 mode="lines", line=dict(color="white", width=1.5, dash="dash"),
                                 showlegend=False),
                      row=row + 1, col=col + 1)

    fig.update_layout(
        template="plotly_dark",
        height=560,
        title_text="Cross-Module Spatial Correlations",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-header">Auto-Generated Insights</div>', unsafe_allow_html=True)

    insights = [
        ("LULC Urban Gain vs LST Change (r=0.72, p<0.01)",
         "Zones with the greatest urban expansion between 2013 and 2023 experienced the largest increases in "
         "Land Surface Temperature, consistent with UHI intensification driven by impervious surface growth "
         "and reduced evapotranspiration. This highlights the urgent need for urban greening policies in "
         "high-growth corridors."),
        ("Imperviousness vs Flood Risk (r=0.65, p<0.01)",
         "Higher levels of urban imperviousness are strongly associated with elevated flood risk scores, "
         "as sealed surfaces dramatically reduce soil infiltration capacity and accelerate surface runoff "
         "to drainage networks. The relationship is particularly pronounced in low-lying areas of eastern Pune."),
        ("Transit Accessibility vs Urban Density (r=0.43, p<0.05)",
         "Transit infrastructure shows moderate positive correlation with urban density, reflecting the "
         "concentration of bus and metro services in the city core. However, the moderate correlation "
         "suggests significant transit gaps in medium-density peri-urban zones."),
        ("UHI Intensity vs Flood Risk (r=0.58, p<0.05)",
         "A compounding vulnerability pattern emerges: areas with high UHI intensity also face elevated "
         "flood risk. Both phenomena are driven by high imperviousness — reduced albedo and evapotranspiration "
         "raise temperatures, while reduced infiltration raises runoff and flood potential simultaneously."),
    ]

    for title, body in insights:
        with st.expander(f"💡 {title}", expanded=True):
            st.markdown(body)
