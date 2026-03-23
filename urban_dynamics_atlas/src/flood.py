"""
flood.py
========
Urban Flood Risk mapping module.

Implements a Multi-Criteria Evaluation (MCE) weighted overlay approach
using six risk factors derived from:
  - SRTM 30 m DEM (elevation, slope, flow accumulation)
  - LULC map (imperviousness proxy)
  - CHIRPS rainfall (annual max daily)
  - OSM waterways (drainage proximity)

All factors are reclassified to a 1–5 risk scale before overlay.
Final risk score is classified into 4 zones: Low / Medium / High / Very High.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RISK_CLASSES = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}

# ---------------------------------------------------------------------------
# DEM conditioning
# ---------------------------------------------------------------------------


def fill_sinks(dem_array: np.ndarray, fill_value: float = 1e-6) -> np.ndarray:
    """Fill sinks in a DEM using an iterative neighbour-minimum approach.

    Parameters
    ----------
    dem_array:
        2-D DEM elevation array (metres).
    fill_value:
        Small increment added to sink cells to enforce flow.

    Returns
    -------
    np.ndarray
        Conditioned DEM with filled sinks.
    """
    from scipy.ndimage import minimum_filter  # type: ignore

    dem = dem_array.astype("float32").copy()
    # Simple pit-filling: replace cell with max(cell, min_of_3x3_neighbours + tiny)
    for _ in range(10):  # iterate to fill nested sinks
        neighbour_min = minimum_filter(dem, size=3, mode="nearest")
        mask = dem < neighbour_min
        dem[mask] = neighbour_min[mask] + fill_value

    logger.info("DEM sinks filled via iterative neighbourhood approach.")
    return dem


def compute_slope(dem_path: Path, out_path: Path | None = None) -> np.ndarray:
    """Compute slope in degrees from a DEM raster.

    Parameters
    ----------
    dem_path:
        Path to the DEM GeoTIFF (projected, metres).
    out_path:
        Optional output path for the slope GeoTIFF.

    Returns
    -------
    np.ndarray
        2-D slope array in degrees.
    """
    import rasterio  # type: ignore
    from scipy.ndimage import sobel  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype("float32")
        res_x, res_y = src.res

    # Sobel-based gradient magnitude → slope
    dzdx = sobel(dem, axis=1) / (8 * res_x)
    dzdy = sobel(dem, axis=0) / (8 * res_y)
    slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    slope_deg = np.degrees(slope_rad).astype("float32")

    if out_path is not None:
        write_array_as_raster(slope_deg, dem_path, out_path)
        logger.info("Slope raster → %s", Path(out_path).name)

    return slope_deg


def compute_flow_accumulation(dem_path: Path) -> np.ndarray:
    """Compute flow accumulation from a DEM using pysheds.

    Parameters
    ----------
    dem_path:
        Path to the DEM GeoTIFF.

    Returns
    -------
    np.ndarray
        2-D flow accumulation array (number of upstream cells).
    """
    try:
        from pysheds.grid import Grid  # type: ignore

        grid = Grid.from_raster(str(dem_path))
        dem = grid.read_raster(str(dem_path))
        pit_filled = grid.fill_pits(dem)
        flooded = grid.fill_depressions(pit_filled)
        inflated = grid.resolve_flats(flooded)
        fdir = grid.flowdir(inflated)
        acc = grid.accumulation(fdir)
        logger.info("Flow accumulation computed using pysheds.")
        return np.asarray(acc).astype("float32")
    except Exception as e:
        logger.warning("pysheds flow accumulation failed (%s); using fallback.", e)
        # Fallback: use DEM rank as proxy
        import rasterio  # type: ignore

        with rasterio.open(dem_path) as src:
            dem = src.read(1).astype("float32")
        from scipy.ndimage import uniform_filter  # type: ignore

        acc = uniform_filter(dem, size=9)
        return (np.max(acc) - acc).astype("float32")


# ---------------------------------------------------------------------------
# Reclassification (unit-testable)
# ---------------------------------------------------------------------------


def reclassify(
    array: np.ndarray,
    breaks: List[float],
    values: List[int],
    nodata: float = np.nan,
) -> np.ndarray:
    """Reclassify a continuous array into discrete integer risk classes.

    Parameters
    ----------
    array:
        Input continuous 2-D array.
    breaks:
        List of *n+1* boundary values defining *n* class intervals.
        Each interval is [breaks[i], breaks[i+1]).
    values:
        List of *n* integer output values, one per interval.
    nodata:
        Value to assign to NaN or out-of-range pixels.

    Returns
    -------
    np.ndarray
        Integer reclassified array (float32 to support NaN nodata).
    """
    assert len(breaks) == len(values) + 1, "len(breaks) must be len(values)+1"
    result = np.full(array.shape, np.nan, dtype="float32")

    for i, val in enumerate(values):
        lo, hi = breaks[i], breaks[i + 1]
        if i == len(values) - 1:
            mask = (array >= lo) & (array <= hi) & np.isfinite(array)
        else:
            mask = (array >= lo) & (array < hi) & np.isfinite(array)
        result[mask] = float(val)

    return result


def _quantile_breaks(array: np.ndarray, n_classes: int = 5) -> List[float]:
    """Generate quantile-based class breaks from a continuous array."""
    flat = array[np.isfinite(array)].flatten()
    quantiles = np.linspace(0, 100, n_classes + 1)
    breaks = [float(np.percentile(flat, q)) for q in quantiles]
    # Ensure last break strictly encompasses maximum
    breaks[-1] = float(np.nanmax(flat)) + 1e-6
    return breaks


# ---------------------------------------------------------------------------
# Distance from drainage
# ---------------------------------------------------------------------------


def compute_distance_from_drainage(
    waterways_gdf,
    ref_raster_path: Path,
    out_path: Path | None = None,
) -> np.ndarray:
    """Compute Euclidean distance raster from OSM waterways.

    Parameters
    ----------
    waterways_gdf:
        GeoDataFrame of waterway linestrings (any CRS; will be reprojected to ref raster CRS).
    ref_raster_path:
        Reference raster providing grid definition (CRS, transform, shape).
    out_path:
        Optional output GeoTIFF path.

    Returns
    -------
    np.ndarray
        2-D distance raster in metres (same grid as ref raster).
    """
    import rasterio  # type: ignore
    from rasterio.features import rasterize  # type: ignore
    from scipy.ndimage import distance_transform_edt  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    with rasterio.open(ref_raster_path) as ref:
        meta = ref.meta.copy()
        transform = ref.transform
        shape = (ref.height, ref.width)
        crs = ref.crs.to_string()

    # Reproject waterways
    wgdf = waterways_gdf.to_crs(crs)
    geometries = [(geom, 1) for geom in wgdf.geometry if geom is not None]

    if geometries:
        water_mask = rasterize(
            geometries, out_shape=shape, transform=transform, fill=0, dtype="uint8"
        )
    else:
        water_mask = np.zeros(shape, dtype="uint8")

    dist = distance_transform_edt(1 - water_mask) * abs(transform.a)  # convert to metres
    dist = dist.astype("float32")

    if out_path is not None:
        write_array_as_raster(dist, ref_raster_path, out_path)
        logger.info("Drainage distance raster → %s", Path(out_path).name)

    return dist


# ---------------------------------------------------------------------------
# Core weighted overlay (unit-testable)
# ---------------------------------------------------------------------------


def weighted_overlay(
    factor_arrays: List[np.ndarray],
    weights: List[float],
    out_path: Path | None = None,
    ref_raster_path: Path | None = None,
) -> np.ndarray:
    """Compute a weighted linear combination of risk factor arrays.

    Parameters
    ----------
    factor_arrays:
        List of 2-D arrays (all same shape), values in 1–5 scale.
    weights:
        List of weights (must sum to 1.0).
    out_path:
        Optional output GeoTIFF path for the score raster.
    ref_raster_path:
        Reference raster for output metadata (required if out_path given).

    Returns
    -------
    np.ndarray
        2-D weighted score array (values in approx 1–5).
    """
    from src.preprocessing import write_array_as_raster  # type: ignore

    if abs(sum(weights) - 1.0) > 1e-6:
        logger.warning("Weights sum to %.4f, not 1.0. Normalising.", sum(weights))
        total = sum(weights)
        weights = [w / total for w in weights]

    score = np.zeros_like(factor_arrays[0], dtype="float64")
    for arr, w in zip(factor_arrays, weights):
        score += arr.astype("float64") * w

    score = score.astype("float32")

    if out_path is not None and ref_raster_path is not None:
        write_array_as_raster(score, ref_raster_path, out_path)
        logger.info("Weighted overlay score → %s", Path(out_path).name)

    return score


# ---------------------------------------------------------------------------
# Risk zone classification
# ---------------------------------------------------------------------------


def classify_risk_zones(
    score_raster_path: Path | None,
    out_path: Path | None = None,
    score_array: np.ndarray | None = None,
    ref_raster_path: Path | None = None,
) -> np.ndarray:
    """Reclassify flood risk score into 4 ordinal classes.

    Mapping:
        [1, 2) → 1 (Low)
        [2, 3) → 2 (Medium)
        [3, 4) → 3 (High)
        [4, 5] → 4 (Very High)

    Parameters
    ----------
    score_raster_path:
        Path to the score GeoTIFF.  One of score_raster_path or score_array required.
    out_path:
        Optional output GeoTIFF path.
    score_array:
        Pre-loaded score array (used if score_raster_path is None).
    ref_raster_path:
        Reference raster for output (required when score_array provided).

    Returns
    -------
    np.ndarray
        2-D integer risk class array (1–4).
    """
    import rasterio  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    if score_raster_path is not None:
        with rasterio.open(score_raster_path) as src:
            score = src.read(1).astype("float32")
            nd = src.nodata
        if nd is not None:
            score[score == nd] = np.nan
        ref = score_raster_path
    else:
        score = score_array.astype("float32")
        ref = ref_raster_path

    risk = reclassify(
        score,
        breaks=[1.0, 2.0, 3.0, 4.0, 5.001],
        values=[1, 2, 3, 4],
    )

    if out_path is not None and ref is not None:
        write_array_as_raster(risk, ref, out_path, dtype="float32", nodata=-9999.0)
        logger.info("Risk zones → %s", Path(out_path).name)

    return risk


# ---------------------------------------------------------------------------
# Build full flood risk map (pipeline convenience function)
# ---------------------------------------------------------------------------


def build_flood_risk_map(
    dem_path: Path,
    lulc_path: Path,
    rainfall_path: Path,
    waterways_gdf,
    out_score_path: Path,
    out_risk_path: Path,
    lulc_urban_class: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end flood risk pipeline for a single year.

    Combines all six factors with MCE weighted overlay.

    Parameters
    ----------
    dem_path, lulc_path, rainfall_path:
        Paths to required input rasters (all co-registered to 30 m grid).
    waterways_gdf:
        OSM waterway GeoDataFrame.
    out_score_path:
        Output path for continuous risk score.
    out_risk_path:
        Output path for 4-class risk zones.
    lulc_urban_class:
        LULC class ID for urban / impervious pixels.

    Returns
    -------
    Tuple (score_array, risk_array)
    """
    import rasterio  # type: ignore

    logger.info("Building flood risk map…")

    # --- Factor A: Elevation ---
    with rasterio.open(dem_path) as src:
        elev = src.read(1).astype("float32")
        nd = src.nodata
    if nd is not None:
        elev[elev == nd] = np.nan
    # Invert and reclassify: lower elevation = higher risk
    elev_inv = np.nanmax(elev) - elev
    breaks_a = _quantile_breaks(elev_inv)
    fa = reclassify(elev_inv, breaks_a, [1, 2, 3, 4, 5])

    # --- Factor B: Slope (flat = high risk) ---
    slope = compute_slope(dem_path)
    fb = reclassify(slope, [0, 2, 5, 8, 15, slope.max() + 1], [5, 4, 3, 2, 1])

    # --- Factor C: Flow accumulation (log-transformed) ---
    flow_acc = compute_flow_accumulation(dem_path)
    log_acc = np.log1p(flow_acc)
    breaks_c = _quantile_breaks(log_acc)
    fc = reclassify(log_acc, breaks_c, [1, 2, 3, 4, 5])

    # --- Factor D: Imperviousness from LULC ---
    with rasterio.open(lulc_path) as src:
        lulc = src.read(1).astype("float32")
    # Map class IDs to risk scores
    imp_map = {1: 5, 6: 4, 2: 3, 4: 2, 3: 1, 5: 1}  # Urban=5 highest
    fd = np.ones_like(lulc, dtype="float32")
    for cid, score in imp_map.items():
        fd[lulc == cid] = score

    # --- Factor E: Rainfall (CHIRPS max daily) ---
    with rasterio.open(rainfall_path) as src:
        rain = src.read(1).astype("float32")
        rnd = src.nodata
    if rnd is not None:
        rain[rain == rnd] = np.nan
    # Resample to match DEM grid via simple crop/pad (assume co-registered)
    rain_resized = _resize_array(rain, fa.shape)
    breaks_e = _quantile_breaks(rain_resized)
    fe = reclassify(rain_resized, breaks_e, [1, 2, 3, 4, 5])

    # --- Factor F: Distance from drainage (inverted) ---
    dist = compute_distance_from_drainage(waterways_gdf, dem_path)
    dist_inv = np.nanmax(dist) - dist
    breaks_f = _quantile_breaks(dist_inv)
    ff = reclassify(dist_inv, breaks_f, [1, 2, 3, 4, 5])

    # Replace NaN with median for overlay computation
    def _fill(arr: np.ndarray) -> np.ndarray:
        med = float(np.nanmedian(arr))
        filled = arr.copy()
        filled[~np.isfinite(filled)] = med
        return filled

    factors = [_fill(f) for f in [fa, fb, fc, fd, fe, ff]]
    weights = [0.25, 0.15, 0.20, 0.20, 0.10, 0.10]

    score = weighted_overlay(factors, weights, out_score_path, dem_path)
    risk = classify_risk_zones(None, out_risk_path, score, dem_path)

    logger.info("Flood risk map complete.")
    return score, risk


def _resize_array(arr: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Naively resize an array to match target shape via zoom."""
    from scipy.ndimage import zoom  # type: ignore

    if arr.shape == target_shape:
        return arr
    zoom_y = target_shape[0] / arr.shape[0]
    zoom_x = target_shape[1] / arr.shape[1]
    return zoom(arr, (zoom_y, zoom_x), order=1).astype("float32")


# ---------------------------------------------------------------------------
# Flood statistics
# ---------------------------------------------------------------------------


def compute_flood_stats(risk_raster_path: Path) -> pd.DataFrame:
    """Compute percentage area in each flood risk class.

    Parameters
    ----------
    risk_raster_path:
        Output of :func:`classify_risk_zones` (values 1–4).

    Returns
    -------
    pd.DataFrame
        Columns: Risk_Class, Label, Pixel_Count, Area_km2, Pct_Area.
    """
    import rasterio  # type: ignore

    with rasterio.open(risk_raster_path) as src:
        risk = src.read(1).astype("float32")
        res = src.res
        nd = src.nodata

    if nd is not None:
        risk[risk == nd] = np.nan

    pixel_area_km2 = (abs(res[0]) * abs(res[1])) / 1e6
    valid_total = np.isfinite(risk).sum()

    rows = []
    for cls_id, label in RISK_CLASSES.items():
        count = int(np.sum(risk == cls_id))
        area = count * pixel_area_km2
        pct = (count / valid_total * 100) if valid_total > 0 else 0.0
        rows.append({"Risk_Class": cls_id, "Label": label, "Pixel_Count": count,
                     "Area_km2": round(area, 2), "Pct_Area": round(pct, 2)})

    return pd.DataFrame(rows)
