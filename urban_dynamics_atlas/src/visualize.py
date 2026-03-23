"""
visualize.py
============
Map and chart generation utilities for the Urban Dynamics Atlas.

Provides convenience wrappers for:
  - Static matplotlib LULC, LST, and flood risk maps
  - Raster → GeoJSON vectorisation for folium export
  - Folium map helpers used by the Streamlit dashboard
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default discrete colour palettes (class_id → hex)
LULC_COLORS: Dict[int, str] = {
    1: "#E53935",  # Urban — red
    2: "#FDD835",  # Agriculture — yellow
    3: "#388E3C",  # Dense Vegetation — dark green
    4: "#A5D6A7",  # Sparse Vegetation — light green
    5: "#1E88E5",  # Waterbody — blue
    6: "#8D6E63",  # Barren Land — brown
}

FLOOD_COLORS: Dict[int, str] = {
    1: "#66BB6A",  # Low — green
    2: "#FFA726",  # Medium — orange
    3: "#EF5350",  # High — red
    4: "#B71C1C",  # Very High — dark red
}

LULC_NAMES: Dict[int, str] = {
    1: "Urban",
    2: "Agriculture",
    3: "Dense Vegetation",
    4: "Sparse Vegetation",
    5: "Waterbody",
    6: "Barren Land",
}


# ---------------------------------------------------------------------------
# Static matplotlib maps
# ---------------------------------------------------------------------------


def plot_lulc_map(
    classified_path: Path,
    out_path: Path,
    title: str = "LULC Classification",
    class_colors: Dict[int, str] | None = None,
    boundary_gdf=None,
) -> None:
    """Plot a classified LULC raster using a discrete colour map.

    Parameters
    ----------
    classified_path:
        Classified GeoTIFF (integer classes 1–6).
    out_path:
        Output PNG path.
    title:
        Map title string.
    class_colors:
        Dict mapping class int → hex colour string (defaults to LULC_COLORS).
    boundary_gdf:
        Optional study boundary to overlay.
    """
    import matplotlib.patches as mpatches  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore
    import rasterio  # type: ignore
    from matplotlib.colors import BoundaryNorm, ListedColormap  # type: ignore

    colors = class_colors or LULC_COLORS
    class_ids = sorted(colors.keys())
    cmap = ListedColormap([colors[c] for c in class_ids])
    bounds = [c - 0.5 for c in class_ids] + [class_ids[-1] + 0.5]
    norm = BoundaryNorm(bounds, cmap.N)

    with rasterio.open(classified_path) as src:
        data = src.read(1).astype("float32")
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        nd = src.nodata

    if nd is not None:
        data[data == nd] = np.nan

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(data, cmap=cmap, norm=norm, extent=extent, origin="upper", interpolation="nearest")

    if boundary_gdf is not None:
        boundary_gdf = boundary_gdf.to_crs(src.crs)
        boundary_gdf.boundary.plot(ax=ax, color="black", linewidth=1.0)

    patches = [mpatches.Patch(color=colors[c], label=LULC_NAMES.get(c, str(c))) for c in class_ids]
    ax.legend(handles=patches, loc="lower right", fontsize=8, framealpha=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("LULC map → %s", Path(out_path).name)


def plot_lst_map(lst_path: Path, out_path: Path, title: str = "Land Surface Temperature (°C)") -> None:
    """Plot a continuous LST raster with a diverging temperature colourmap.

    Parameters
    ----------
    lst_path:
        LST GeoTIFF (values in °C).
    out_path:
        Output PNG path.
    title:
        Map title.
    """
    import matplotlib.pyplot as plt  # type: ignore
    import rasterio  # type: ignore

    with rasterio.open(lst_path) as src:
        lst = src.read(1).astype("float32")
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        nd = src.nodata

    if nd is not None:
        lst[lst == nd] = np.nan

    fig, ax = plt.subplots(figsize=(10, 8))
    vmin, vmax = float(np.nanpercentile(lst, 2)), float(np.nanpercentile(lst, 98))
    im = ax.imshow(lst, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, extent=extent, origin="upper")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("LST (°C)", fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("LST map → %s", Path(out_path).name)


def plot_flood_risk_map(
    risk_path: Path,
    out_path: Path,
    title: str = "Urban Flood Risk Zones",
) -> None:
    """Plot a 4-class flood risk raster.

    Parameters
    ----------
    risk_path:
        Risk GeoTIFF (values 1–4).
    out_path:
        Output PNG path.
    title:
        Map title.
    """
    import matplotlib.patches as mpatches  # type: ignore
    import matplotlib.pyplot as plt  # type: ignore
    import rasterio  # type: ignore
    from matplotlib.colors import BoundaryNorm, ListedColormap  # type: ignore

    colors = FLOOD_COLORS
    cids = [1, 2, 3, 4]
    cmap = ListedColormap([colors[c] for c in cids])
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5]
    norm = BoundaryNorm(bounds, cmap.N)

    with rasterio.open(risk_path) as src:
        data = src.read(1).astype("float32")
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        nd = src.nodata

    if nd is not None:
        data[data == nd] = np.nan

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(data, cmap=cmap, norm=norm, extent=extent, origin="upper", interpolation="nearest")

    labels = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
    patches = [mpatches.Patch(color=colors[c], label=labels[c]) for c in cids]
    ax.legend(handles=patches, loc="lower right", fontsize=9, title="Risk Level", framealpha=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Flood risk map → %s", Path(out_path).name)


# ---------------------------------------------------------------------------
# Raster → GeoJSON (for folium)
# ---------------------------------------------------------------------------


def export_raster_to_geojson(
    raster_path: Path,
    out_path: Path,
    class_values: List[int] | None = None,
    simplify_tolerance: float = 50.0,
) -> None:
    """Vectorise a classified raster to GeoJSON for use in folium maps.

    Parameters
    ----------
    raster_path:
        Input GeoTIFF (integer classes).
    out_path:
        Output GeoJSON path.
    class_values:
        Class IDs to include (all others masked). If None, all non-nodata values.
    simplify_tolerance:
        Polygon simplification tolerance in the raster CRS units (metres).
    """
    import geopandas as gpd  # type: ignore
    import rasterio  # type: ignore
    from rasterio.features import shapes  # type: ignore
    from shapely.geometry import shape  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(raster_path) as src:
        data = src.read(1).astype("int32")
        transform = src.transform
        crs = src.crs.to_string()
        nd = int(src.nodata or 0)

    mask = data != nd
    if class_values:
        mask &= np.isin(data, class_values)

    features = []
    for geom, val in shapes(data.astype("int32"), mask=mask.astype("uint8"), transform=transform):
        poly = shape(geom).simplify(simplify_tolerance, preserve_topology=True)
        features.append({"geometry": poly, "class_id": int(val)})

    gdf = gpd.GeoDataFrame(features, crs=crs).to_crs("EPSG:4326")
    gdf.to_file(str(out_path), driver="GeoJSON")
    logger.info("GeoJSON export → %s  (%d features)", out_path.name, len(gdf))


# ---------------------------------------------------------------------------
# Folium map builder helpers
# ---------------------------------------------------------------------------


def build_folium_basemap(center_lat: float, center_lon: float, zoom: int = 11):
    """Create a folium Map centred on the study city.

    Parameters
    ----------
    center_lat, center_lon:
        Map centre coordinates (EPSG:4326).
    zoom:
        Initial zoom level.

    Returns
    -------
    folium.Map
    """
    import folium  # type: ignore

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="CartoDB Positron",
    )
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def add_geojson_choropleth(
    m,
    geojson_path: Path,
    value_field: str,
    color_map: Dict,
    layer_name: str = "Layer",
    tooltip_fields: List[str] | None = None,
):
    """Add a coloured GeoJSON overlay to a folium map.

    Parameters
    ----------
    m:
        folium.Map object.
    geojson_path:
        Path to GeoJSON file.
    value_field:
        Field name used to determine colour.
    color_map:
        Dict mapping value → hex colour.
    layer_name:
        Layer control label.
    tooltip_fields:
        Fields to show in tooltip popup.
    """
    import folium  # type: ignore
    import geopandas as gpd  # type: ignore

    gdf = gpd.read_file(str(geojson_path))

    def style_fn(feature):
        val = feature["properties"].get(value_field, 0)
        fill = color_map.get(int(val) if val else 0, "#AAAAAA")
        return {"fillColor": fill, "color": "black", "weight": 0.5, "fillOpacity": 0.65}

    tooltip = folium.GeoJsonTooltip(fields=tooltip_fields or [value_field]) if tooltip_fields else None

    folium.GeoJson(
        str(geojson_path),
        name=layer_name,
        style_function=style_fn,
        tooltip=tooltip,
    ).add_to(m)

    logger.info("GeoJSON layer '%s' added to folium map.", layer_name)
    return m
