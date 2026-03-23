"""
transit.py
==========
Public Transit Accessibility Analysis module.

Implements:
  - OSMnx walkable street network download
  - Transit stop isochrone generation (5, 10, 15 min)
  - Accessibility score raster (1 / (distance + 1))
  - Coverage ratio, transit density, underserved zone identification
  - Network centrality analysis

All spatial operations in EPSG:32643 (UTM 43N); outputs in EPSG:4326 for export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

WALK_SPEED_M_PER_MIN = 83.0  # ~5 km/h
ANALYSIS_CRS = "EPSG:32643"


# ---------------------------------------------------------------------------
# Network download
# ---------------------------------------------------------------------------


def download_walk_network(boundary_gdf):
    """Download a walkable pedestrian street network from OSM for the study area.

    Parameters
    ----------
    boundary_gdf:
        Study-area GeoDataFrame in any CRS.

    Returns
    -------
    networkx.MultiDiGraph
        Walk network graph with edge travel times (seconds) added.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError as exc:
        raise ImportError("Install osmnx: pip install osmnx") from exc

    boundary_4326 = boundary_gdf.to_crs(epsg=4326)
    polygon = boundary_4326.unary_union

    logger.info("Downloading walk network from OSM…")
    G = ox.graph_from_polygon(polygon, network_type="walk", retain_all=False)
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    logger.info("Walk network downloaded: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G


# ---------------------------------------------------------------------------
# Isochrones
# ---------------------------------------------------------------------------


def compute_isochrones(
    G,
    stops_gdf,
    minutes_list: List[int] | None = None,
) -> "gpd.GeoDataFrame":
    """Generate walking isochrone polygons from transit stops.

    Parameters
    ----------
    G:
        Walk networkx graph (with travel_time edge attribute).
    stops_gdf:
        Point GeoDataFrame of transit stops (EPSG:4326).
    minutes_list:
        Walking time thresholds in minutes (default: [5, 10, 15]).

    Returns
    -------
    gpd.GeoDataFrame
        Polygons with columns: stop_index, minutes, geometry (EPSG:4326).
    """
    import geopandas as gpd  # type: ignore
    import networkx as nx  # type: ignore
    import osmnx as ox  # type: ignore
    from shapely.geometry import MultiPolygon, Polygon  # type: ignore
    from shapely.ops import unary_union  # type: ignore

    if minutes_list is None:
        minutes_list = [5, 10, 15]

    stops_4326 = stops_gdf.to_crs(epsg=4326) if stops_gdf.crs and stops_gdf.crs.to_epsg() != 4326 else stops_gdf

    rows = []
    for idx, stop_row in stops_4326.iterrows():
        pt = stop_row.geometry
        if pt is None:
            continue
        # Nearest graph node
        nearest_node = ox.nearest_nodes(G, X=pt.x, Y=pt.y)

        for mins in minutes_list:
            cutoff_sec = mins * 60
            # Subgraph of reachable nodes within cutoff travel time
            reachable = nx.single_source_dijkstra_path_length(
                G, nearest_node, cutoff=cutoff_sec, weight="travel_time"
            )
            node_ids = list(reachable.keys())
            if not node_ids:
                continue

            node_pts = [
                (G.nodes[n]["x"], G.nodes[n]["y"]) for n in node_ids
            ]
            from shapely.geometry import MultiPoint  # type: ignore

            poly = MultiPoint(node_pts).convex_hull
            rows.append({"stop_index": idx, "minutes": mins, "geometry": poly})

    iso_gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    logger.info("Generated %d isochrone polygons for %d stops.", len(iso_gdf), len(stops_4326))
    return iso_gdf


# ---------------------------------------------------------------------------
# Accessibility score raster (unit-testable)
# ---------------------------------------------------------------------------


def compute_accessibility_score(
    stops_gdf,
    ref_raster_path: Path,
    out_path: Path | None = None,
) -> np.ndarray:
    """Compute a continuous accessibility score raster: score = 1 / (dist_m + 1).

    Higher values indicate better transit accessibility.

    Parameters
    ----------
    stops_gdf:
        Point GeoDataFrame of transit stops (any CRS).
    ref_raster_path:
        Reference raster defining the output grid (CRS, transform, shape).
    out_path:
        Optional output GeoTIFF path.

    Returns
    -------
    np.ndarray
        2-D accessibility score array (values in (0, 1]).
    """
    import rasterio  # type: ignore
    from rasterio.features import rasterize  # type: ignore
    from scipy.ndimage import distance_transform_edt  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    with rasterio.open(ref_raster_path) as ref:
        shape = (ref.height, ref.width)
        transform = ref.transform
        crs = ref.crs.to_string()
        res_m = abs(transform.a)

    stops_proj = stops_gdf.to_crs(crs)

    # Rasterise stop locations
    geoms = [(geom, 1) for geom in stops_proj.geometry if geom is not None]
    if geoms:
        stop_mask = rasterize(
            geoms, out_shape=shape, transform=transform, fill=0, dtype="uint8"
        )
    else:
        stop_mask = np.zeros(shape, dtype="uint8")

    # Euclidean distance in pixels → convert to metres
    dist_px = distance_transform_edt(1 - stop_mask)
    dist_m = dist_px * res_m

    score = (1.0 / (dist_m + 1.0)).astype("float32")

    if out_path is not None:
        write_array_as_raster(score, ref_raster_path, out_path)
        logger.info("Accessibility score raster → %s", Path(out_path).name)

    return score


# ---------------------------------------------------------------------------
# Coverage ratio
# ---------------------------------------------------------------------------


def compute_transit_coverage(
    stops_gdf,
    boundary_gdf,
    buffer_m: float = 500.0,
) -> float:
    """Compute the fraction of study area within *buffer_m* of any transit stop.

    Parameters
    ----------
    stops_gdf:
        Point GeoDataFrame of transit stops.
    boundary_gdf:
        Study-area polygon GeoDataFrame.
    buffer_m:
        Buffer distance in metres.

    Returns
    -------
    float
        Coverage ratio [0, 1].
    """
    from shapely.ops import unary_union  # type: ignore

    stops_proj = stops_gdf.to_crs(ANALYSIS_CRS)
    boundary_proj = boundary_gdf.to_crs(ANALYSIS_CRS)

    if len(stops_proj) == 0:
        logger.warning("No transit stops — coverage = 0.")
        return 0.0

    buffered = unary_union(stops_proj.geometry.buffer(buffer_m))
    study_area = unary_union(boundary_proj.geometry)
    intersection = buffered.intersection(study_area)

    ratio = intersection.area / study_area.area if study_area.area > 0 else 0.0
    logger.info("Transit coverage (%.0fm buffer): %.2f%%", buffer_m, ratio * 100)
    return float(ratio)


# ---------------------------------------------------------------------------
# Transit density per zone
# ---------------------------------------------------------------------------


def compute_transit_density(stops_gdf, zones_gdf) -> "gpd.GeoDataFrame":
    """Append stops-per-km² to each zone polygon.

    Parameters
    ----------
    stops_gdf:
        Point GeoDataFrame of transit stops.
    zones_gdf:
        Polygon GeoDataFrame of analysis zones (wards/grids).

    Returns
    -------
    gpd.GeoDataFrame
        zones_gdf with new columns: stop_count, area_km2, stops_per_km2.
    """
    import geopandas as gpd  # type: ignore

    stops_proj = stops_gdf.to_crs(ANALYSIS_CRS)
    zones_proj = zones_gdf.to_crs(ANALYSIS_CRS)

    joined = gpd.sjoin(stops_proj, zones_proj, how="right", predicate="within")
    counts = joined.groupby(joined.index_right if "index_right" in joined.columns else joined.index).size()

    zones_proj = zones_proj.copy()
    zones_proj["stop_count"] = zones_proj.index.map(counts).fillna(0).astype(int)
    zones_proj["area_km2"] = zones_proj.geometry.area / 1e6
    zones_proj["stops_per_km2"] = zones_proj["stop_count"] / zones_proj["area_km2"].replace(0, np.nan)

    logger.info("Transit density computed for %d zones.", len(zones_proj))
    return zones_proj


# ---------------------------------------------------------------------------
# Underserved zones
# ---------------------------------------------------------------------------


def identify_underserved_zones(
    access_score_path: Path,
    lulc_path: Path,
    pop_path: Path | None,
    threshold: float = 0.01,
    urban_class_id: int = 1,
    out_path: Path | None = None,
) -> "gpd.GeoDataFrame":
    """Identify urban pixels with low transit accessibility and estimate affected population.

    Parameters
    ----------
    access_score_path:
        Accessibility score raster (values 0–1).
    lulc_path:
        LULC classified raster (same grid).
    pop_path:
        WorldPop 100m population count raster (optional; used for population estimate).
    threshold:
        Score below which a pixel is deemed underserved.
    urban_class_id:
        LULC class ID for urban areas.
    out_path:
        Optional output GeoJSON path.

    Returns
    -------
    gpd.GeoDataFrame
        Polygon features of underserved zones with estimated population.
    """
    import geopandas as gpd  # type: ignore
    import rasterio  # type: ignore
    from rasterio.features import shapes  # type: ignore
    from shapely.geometry import shape  # type: ignore

    with rasterio.open(access_score_path) as src:
        score = src.read(1).astype("float32")
        transform = src.transform
        crs = src.crs.to_string()
        nd = src.nodata
    if nd is not None:
        score[score == nd] = np.nan

    with rasterio.open(lulc_path) as src:
        lulc = src.read(1).astype("int16")
        nd_l = int(src.nodata or 0)

    underserved_mask = (score < threshold) & (lulc == urban_class_id) & (lulc != nd_l)
    underserved_mask = underserved_mask.astype("uint8")

    # Vectorise underserved mask
    result = []
    for geom, val in shapes(underserved_mask, transform=transform):
        if val == 1:
            result.append({"geometry": shape(geom), "score_threshold": threshold})

    gdf = gpd.GeoDataFrame(result, crs=crs)

    # Population overlay
    if pop_path is not None and gdf is not None and len(gdf) > 0:
        try:
            from rasterstats import zonal_stats  # type: ignore  # noqa
        except ImportError:
            logger.warning("rasterstats not installed; skipping population overlay.")
        else:
            stats = zonal_stats(
                gdf.to_crs("EPSG:4326"),
                str(pop_path),
                stats=["sum"],
                all_touched=True,
            )
            gdf["pop_estimate"] = [s.get("sum", 0) or 0 for s in stats]

    if out_path is not None and len(gdf) > 0:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_crs("EPSG:4326").to_file(str(out_path), driver="GeoJSON")
        logger.info("Underserved zones → %s  (%d polygons)", out_path.name, len(gdf))

    return gdf


# ---------------------------------------------------------------------------
# Network centrality
# ---------------------------------------------------------------------------


def compute_betweenness_centrality(G, n_sample: int = 200, seed: int = 42) -> dict:
    """Compute approximate betweenness centrality for graph nodes.

    Parameters
    ----------
    G:
        OSMnx walk network graph.
    n_sample:
        Number of sample nodes for approximate computation (scales better).
    seed:
        Random seed.

    Returns
    -------
    dict
        node_id → centrality score.
    """
    import networkx as nx  # type: ignore

    centrality = nx.betweenness_centrality(
        G, k=min(n_sample, G.number_of_nodes()), seed=seed, weight="travel_time"
    )
    logger.info("Betweenness centrality computed for %d nodes.", len(centrality))
    return centrality
