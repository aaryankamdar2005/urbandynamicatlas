"""
data_download.py
================
Handles all remote data acquisition for the Urban Dynamics Atlas project.

Sources:
  - Google Earth Engine (Sentinel-2, Landsat, SRTM, CHIRPS, WorldPop)
  - OpenStreetMap via osmnx (transit stops, waterways, road network)

Usage:
  Authenticate with GEE first:
      import ee; ee.Authenticate(); ee.Initialize(project='your-project')
  Then call individual download functions or run this module as a script.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GEE helpers
# ---------------------------------------------------------------------------

def authenticate_gee(project: str | None = None) -> None:
    """Authenticate and initialise the Google Earth Engine session.

    Parameters
    ----------
    project:
        GEE cloud project ID. If *None*, ee.Initialize() uses the
        previously cached credentials.

    Raises
    ------
    ImportError
        If ``earthengine-api`` is not installed.
    """
    try:
        import ee  # type: ignore
    except ImportError as exc:
        raise ImportError("Install earthengine-api: pip install earthengine-api") from exc

    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        logger.info("GEE initialised successfully.")
    except Exception:
        logger.info("GEE not yet authenticated — running ee.Authenticate().")
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        logger.info("GEE authenticated and initialised.")


def _gdf_to_ee_geometry(boundary_gdf: gpd.GeoDataFrame):
    """Convert a GeoDataFrame boundary to a GEE geometry in EPSG:4326.

    Parameters
    ----------
    boundary_gdf:
        Study-area boundary (any CRS).

    Returns
    -------
    ee.Geometry
    """
    import ee  # type: ignore

    boundary_4326 = boundary_gdf.to_crs(epsg=4326)
    geojson = boundary_4326.unary_union.__geo_interface__
    return ee.Geometry(geojson)


def _export_gee_image(
    image,
    description: str,
    out_path: Path,
    region,
    scale: int = 30,
    crs: str = "EPSG:4326",
) -> None:
    """Export a GEE image to Google Drive and optionally wait for completion.

    Parameters
    ----------
    image:
        ee.Image to export.
    description:
        Human-readable task description and filename (no extension).
    out_path:
        Local path where the exported file will eventually be saved.
        (The function exports to Drive; the user must download manually
         or use geemap.download_ee_image for direct download.)
    region:
        ee.Geometry for the export boundary.
    scale:
        Pixel resolution in metres.
    crs:
        Output coordinate reference system.
    """
    import ee  # type: ignore

    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder="urban_dynamics_atlas",
        fileNamePrefix=description,
        region=region,
        scale=scale,
        crs=crs,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task.start()
    logger.info("GEE export task started: %s → Drive/urban_dynamics_atlas/%s.tif", description, description)
    logger.info("Monitor at https://code.earthengine.google.com/tasks")


# ---------------------------------------------------------------------------
# Sentinel-2 composite
# ---------------------------------------------------------------------------

def download_sentinel2_composite(
    boundary_gdf: gpd.GeoDataFrame,
    year: int,
    out_path: Path,
    start_month: int = 11,
    end_month: int = 2,
    max_cloud_pct: float = 20.0,
) -> None:
    """Build and export a Sentinel-2 L2A dry-season median composite via GEE.

    Bands exported: B2, B3, B4, B8, B11, B12 (surface reflectance, ÷10000).
    The composite covers November of *year* to February of *year+1*.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.
    year:
        Baseline year (start of dry season window).
    out_path:
        Intended local output path (used only for logging; export goes to Drive).
    start_month:
        Start month of dry season filter (default 11 = November).
    end_month:
        End month of dry season filter (default 2 = February next year).
    max_cloud_pct:
        Maximum cloud cover percentage for image filtering.
    """
    import ee  # type: ignore

    region = _gdf_to_ee_geometry(boundary_gdf)
    start_date = f"{year}-{start_month:02d}-01"
    end_date = f"{year + 1}-{end_month:02d}-28"

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
        .select(["B2", "B3", "B4", "B8", "B11", "B12"])
        .median()
        .divide(10000)
        .clip(region)
    )

    description = f"S2_composite_{year}"
    _export_gee_image(s2, description, out_path, region, scale=10)
    logger.info("Sentinel-2 composite export queued for year %d → %s", year, out_path)


# ---------------------------------------------------------------------------
# Landsat thermal
# ---------------------------------------------------------------------------

def download_landsat_thermal(
    boundary_gdf: gpd.GeoDataFrame,
    year: int,
    out_path: Path,
) -> None:
    """Export a Landsat 8/9 Band 10 (thermal) median composite via GEE.

    The image is exported at 30 m (resampled from native 100 m).

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.
    year:
        Target year.
    out_path:
        Intended local output path.
    """
    import ee  # type: ignore

    region = _gdf_to_ee_geometry(boundary_gdf)
    start_date = f"{year}-11-01"
    end_date = f"{year + 1}-02-28"

    collection_id = "LANDSAT/LC09/C02/T1_L2" if year >= 2022 else "LANDSAT/LC08/C02/T1_L2"

    landsat = (
        ee.ImageCollection(collection_id)
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .select(["ST_B10"])
        .median()
        .clip(region)
    )

    description = f"Landsat_B10_{year}"
    _export_gee_image(landsat, description, out_path, region, scale=30)
    logger.info("Landsat thermal export queued for year %d → %s", year, out_path)


# ---------------------------------------------------------------------------
# SRTM DEM
# ---------------------------------------------------------------------------

def download_srtm_dem(boundary_gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    """Export the USGS SRTM 30 m DEM clipped to the study area via GEE.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.
    out_path:
        Intended local output path.
    """
    import ee  # type: ignore

    region = _gdf_to_ee_geometry(boundary_gdf)
    dem = ee.Image("USGS/SRTMGL1_003").clip(region)
    _export_gee_image(dem, "SRTM_DEM_30m", out_path, region, scale=30)
    logger.info("SRTM DEM export queued → %s", out_path)


# ---------------------------------------------------------------------------
# CHIRPS rainfall
# ---------------------------------------------------------------------------

def download_chirps_rainfall(
    boundary_gdf: gpd.GeoDataFrame,
    year: int,
    out_path: Path,
) -> None:
    """Export annual maximum daily rainfall from CHIRPS via GEE.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.
    year:
        Target year.
    out_path:
        Intended local output path.
    """
    import ee  # type: ignore

    region = _gdf_to_ee_geometry(boundary_gdf)
    chirps = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .select("precipitation")
        .max()  # annual maximum daily rainfall
        .clip(region)
    )
    description = f"CHIRPS_maxRainfall_{year}"
    _export_gee_image(chirps, description, out_path, region, scale=5566)  # native ~5.5 km
    logger.info("CHIRPS rainfall export queued for year %d → %s", year, out_path)


# ---------------------------------------------------------------------------
# WorldPop population grid
# ---------------------------------------------------------------------------

def download_worldpop(
    boundary_gdf: gpd.GeoDataFrame,
    year: int,
    out_path: Path,
) -> None:
    """Export WorldPop 100 m population count raster via GEE.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.
    year:
        Target year (WorldPop available 2000-2020).
    out_path:
        Intended local output path.
    """
    import ee  # type: ignore

    region = _gdf_to_ee_geometry(boundary_gdf)
    # WorldPop unconstrained individual countries UN adjusted
    pop = (
        ee.ImageCollection("WorldPop/GP/100m/pop")
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .first()
        .clip(region)
    )
    description = f"WorldPop_{year}"
    _export_gee_image(pop, description, out_path, region, scale=100)
    logger.info("WorldPop export queued for year %d → %s", year, out_path)


# ---------------------------------------------------------------------------
# OSM data via osmnx
# ---------------------------------------------------------------------------

def download_osm_transit_stops(boundary_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Download public transit stops (bus, metro, train) from OSM.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon; used to form the OSM query boundary.

    Returns
    -------
    gpd.GeoDataFrame
        Point GeoDataFrame of transit stops in EPSG:4326.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError as exc:
        raise ImportError("Install osmnx: pip install osmnx") from exc

    boundary_4326 = boundary_gdf.to_crs(epsg=4326)
    polygon = boundary_4326.unary_union

    tags = {
        "public_transport": ["stop_position", "station", "platform"],
        "highway": "bus_stop",
        "railway": ["station", "halt", "tram_stop"],
    }

    try:
        stops_gdf = ox.features_from_polygon(polygon, tags=tags)
        stops_gdf = stops_gdf[stops_gdf.geometry.geom_type == "Point"].copy()
        logger.info("Downloaded %d transit stops from OSM.", len(stops_gdf))
    except Exception as exc:
        logger.warning("OSM transit stop download failed: %s. Returning empty GeoDataFrame.", exc)
        stops_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    return stops_gdf


def download_osm_waterways(boundary_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Download waterway linestrings from OSM.

    Parameters
    ----------
    boundary_gdf:
        Study-area polygon in any CRS.

    Returns
    -------
    gpd.GeoDataFrame
        Line GeoDataFrame of waterways in EPSG:4326.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError as exc:
        raise ImportError("Install osmnx: pip install osmnx") from exc

    boundary_4326 = boundary_gdf.to_crs(epsg=4326)
    polygon = boundary_4326.unary_union

    tags = {"waterway": True}
    try:
        waterways_gdf = ox.features_from_polygon(polygon, tags=tags)
        logger.info("Downloaded %d waterway features from OSM.", len(waterways_gdf))
    except Exception as exc:
        logger.warning("OSM waterway download failed: %s. Returning empty GeoDataFrame.", exc)
        waterways_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    return waterways_gdf


# ---------------------------------------------------------------------------
# Demo / synthetic data generator
# ---------------------------------------------------------------------------

def generate_demo_raster(
    out_path: Path,
    n_rows: int = 300,
    n_cols: int = 300,
    n_bands: int = 1,
    dtype: str = "float32",
    nodata: float = -9999.0,
    seed: int = 42,
) -> None:
    """Generate a synthetic random raster for demo / unit-test purposes.

    Parameters
    ----------
    out_path:
        Output GeoTIFF path.
    n_rows, n_cols:
        Raster dimensions in pixels.
    n_bands:
        Number of bands.
    dtype:
        NumPy dtype string.
    nodata:
        No-data fill value.
    seed:
        Random seed for reproducibility.
    """
    import rasterio  # type: ignore
    from rasterio.transform import from_bounds  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    data = rng.random((n_bands, n_rows, n_cols)).astype(dtype)

    # Pune approx bounding box in UTM 43N (EPSG:32643)
    left, bottom, right, top = 718000, 2030000, 764000, 2076000
    transform = from_bounds(left, bottom, right, top, n_cols, n_rows)

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=n_rows,
        width=n_cols,
        count=n_bands,
        dtype=dtype,
        crs="EPSG:32643",
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)

    logger.info("Demo raster written: %s  [%d bands, %dx%d]", out_path, n_bands, n_rows, n_cols)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger.info("data_download.py — run individual functions from notebooks or src modules.")
    logger.info("To authenticate GEE: python -c \"import ee; ee.Authenticate()\"")
