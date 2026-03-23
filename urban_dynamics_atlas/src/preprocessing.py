"""
preprocessing.py
================
Raster and vector preprocessing utilities for the Urban Dynamics Atlas.

All analysis is performed in EPSG:32643 (UTM Zone 43N). This module provides
functions for reprojection, clipping, resampling, spectral index computation,
cloud masking, and band stacking.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

ANALYSIS_CRS = "EPSG:32643"
WEB_CRS = "EPSG:4326"
TARGET_RESOLUTION_M = 30  # metres

# ---------------------------------------------------------------------------
# CRS / reprojection
# ---------------------------------------------------------------------------


def reproject_raster(src_path: Path, dst_path: Path, dst_crs: str = ANALYSIS_CRS) -> None:
    """Reproject a raster to a target CRS, preserving nodata values.

    Parameters
    ----------
    src_path:
        Path to the source GeoTIFF.
    dst_path:
        Path for the output reprojected GeoTIFF.
    dst_crs:
        Target CRS string (e.g. ``"EPSG:32643"``).
    """
    import rasterio  # type: ignore
    from rasterio.warp import calculate_default_transform, reproject, Resampling  # type: ignore

    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        kwargs = src.meta.copy()
        kwargs.update(
            {
                "crs": dst_crs,
                "transform": transform,
                "width": width,
                "height": height,
            }
        )

        with rasterio.open(dst_path, "w", **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )

    logger.info("Reprojected %s → %s  [CRS: %s]", src_path.name, dst_path.name, dst_crs)


# ---------------------------------------------------------------------------
# Clip to study boundary
# ---------------------------------------------------------------------------


def clip_raster_to_boundary(
    raster_path: Path,
    boundary_gdf,
    out_path: Path,
) -> None:
    """Clip a raster to a GeoDataFrame boundary polygon using rasterio.mask.

    Parameters
    ----------
    raster_path:
        Path to the input GeoTIFF (must share CRS with boundary_gdf).
    boundary_gdf:
        GeoDataFrame defining the clip extent.
    out_path:
        Path for the clipped output GeoTIFF.
    """
    import rasterio  # type: ignore
    from rasterio.mask import mask as rio_mask  # type: ignore
    from shapely.geometry import mapping  # type: ignore

    raster_path = Path(raster_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(raster_path) as src:
        # Reproject boundary to match raster CRS
        boundary_reprojected = boundary_gdf.to_crs(src.crs.to_string())
        shapes = [mapping(geom) for geom in boundary_reprojected.geometry]
        out_image, out_transform = rio_mask(src, shapes, crop=True, nodata=src.nodata)
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
            }
        )

        with rasterio.open(out_path, "w", **out_meta) as dst:
            dst.write(out_image)

    logger.info("Clipped %s → %s", raster_path.name, out_path.name)


# ---------------------------------------------------------------------------
# Resample
# ---------------------------------------------------------------------------


def resample_raster(src_path: Path, dst_path: Path, res_m: int = TARGET_RESOLUTION_M) -> None:
    """Resample a raster to a target pixel size in metres.

    Parameters
    ----------
    src_path:
        Input GeoTIFF (must be in a projected metric CRS).
    dst_path:
        Output resampled GeoTIFF.
    res_m:
        Target resolution in metres (default 30).
    """
    import rasterio  # type: ignore
    from rasterio.enums import Resampling  # type: ignore
    from rasterio.transform import from_origin  # type: ignore

    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(src_path) as src:
        scale_x = src.res[0] / res_m
        scale_y = src.res[1] / res_m
        new_width = int(src.width * scale_x)
        new_height = int(src.height * scale_y)

        data = src.read(
            out_shape=(src.count, new_height, new_width),
            resampling=Resampling.bilinear,
        )

        new_transform = src.transform * src.transform.scale(
            src.width / new_width, src.height / new_height
        )

        meta = src.meta.copy()
        meta.update({"width": new_width, "height": new_height, "transform": new_transform})

        with rasterio.open(dst_path, "w", **meta) as dst:
            dst.write(data)

    logger.info("Resampled %s → %s  [%dm resolution]", src_path.name, dst_path.name, res_m)


# ---------------------------------------------------------------------------
# Spectral indices
# ---------------------------------------------------------------------------


def compute_spectral_indices(raster_path: Path) -> Dict[str, np.ndarray]:
    """Compute NDVI, NDWI, NDBI, and BSI from a Sentinel-2 multi-band raster.

    Expected band order: B2, B3, B4, B8, B11, B12 (surface reflectance, 0–1).

    Parameters
    ----------
    raster_path:
        Path to the 6-band Sentinel-2 GeoTIFF.

    Returns
    -------
    dict
        Keys: ``"NDVI"``, ``"NDWI"``, ``"NDBI"``, ``"BSI"``.
        Values: 2-D NumPy float32 arrays (same spatial dimensions as input).
    """
    import rasterio  # type: ignore

    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        b2 = src.read(1).astype("float32")  # Blue
        b3 = src.read(2).astype("float32")  # Green
        b4 = src.read(3).astype("float32")  # Red
        b8 = src.read(4).astype("float32")  # NIR
        b11 = src.read(5).astype("float32")  # SWIR1
        b12 = src.read(6).astype("float32")  # SWIR2

    # Mask nodata
    if nodata is not None:
        mask = (
            (b2 == nodata) | (b3 == nodata) | (b4 == nodata)
            | (b8 == nodata) | (b11 == nodata) | (b12 == nodata)
        )
    else:
        mask = np.zeros_like(b2, dtype=bool)

    def safe_index(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            idx = np.where(den != 0, num / den, np.nan).astype("float32")
        idx[mask] = np.nan
        return idx

    ndvi = safe_index(b8 - b4, b8 + b4)
    ndwi = safe_index(b3 - b8, b3 + b8)
    ndbi = safe_index(b11 - b8, b11 + b8)
    bsi = safe_index((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2))

    indices = {"NDVI": ndvi, "NDWI": ndwi, "NDBI": ndbi, "BSI": bsi}
    logger.info("Computed spectral indices from %s.", raster_path.name)
    return indices


# ---------------------------------------------------------------------------
# Cloud mask (Sentinel-2 SCL)
# ---------------------------------------------------------------------------


def apply_cloud_mask_s2(
    image_array: np.ndarray,
    scl_band: np.ndarray,
    cloud_classes: list[int] | None = None,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Mask cloud pixels in a Sentinel-2 band array using the SCL band.

    Parameters
    ----------
    image_array:
        2-D or 3-D (bands, rows, cols) array of spectral values.
    scl_band:
        2-D SCL integer array (same spatial dims as image_array).
    cloud_classes:
        SCL class values to treat as cloud (default: 3,8,9,10 = cloud shadow,
        medium/high probability cloud, thin cirrus).
    fill_value:
        Value to assign to masked pixels.

    Returns
    -------
    np.ndarray
        Cloud-masked array (same shape as *image_array*).
    """
    if cloud_classes is None:
        cloud_classes = [3, 8, 9, 10]  # cloud shadow, cloud medium/high/cirrus

    cloud_mask = np.isin(scl_band, cloud_classes)
    result = image_array.copy().astype("float32")
    if result.ndim == 3:
        result[:, cloud_mask] = fill_value
    else:
        result[cloud_mask] = fill_value

    pct_masked = cloud_mask.mean() * 100
    logger.info("Cloud mask applied: %.1f%% pixels masked.", pct_masked)
    return result


# ---------------------------------------------------------------------------
# Band stacking
# ---------------------------------------------------------------------------


def stack_bands(raster_paths: list[Path], out_path: Path) -> None:
    """Stack multiple single-band GeoTIFFs into one multi-band GeoTIFF.

    All input rasters must share the same CRS, transform, and dimensions.

    Parameters
    ----------
    raster_paths:
        Ordered list of single-band GeoTIFF paths.
    out_path:
        Output multi-band GeoTIFF path.
    """
    import rasterio  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bands = []
    meta = None
    for path in raster_paths:
        with rasterio.open(path) as src:
            if meta is None:
                meta = src.meta.copy()
            bands.append(src.read(1))

    if meta is None:
        raise ValueError("No raster paths provided to stack_bands.")

    meta.update({"count": len(bands)})
    with rasterio.open(out_path, "w", **meta) as dst:
        for i, band in enumerate(bands, start=1):
            dst.write(band, i)

    logger.info("Stacked %d bands → %s", len(bands), out_path.name)


# ---------------------------------------------------------------------------
# Save array as raster (utility)
# ---------------------------------------------------------------------------


def write_array_as_raster(
    array: np.ndarray,
    ref_raster_path: Path,
    out_path: Path,
    dtype: str = "float32",
    nodata: float = -9999.0,
) -> None:
    """Write a 2-D NumPy array to a GeoTIFF using a reference raster for metadata.

    Parameters
    ----------
    array:
        2-D array to write.
    ref_raster_path:
        Path to a reference raster providing CRS, transform, and dimensions.
    out_path:
        Output GeoTIFF path.
    dtype:
        NumPy dtype string for the output.
    nodata:
        No-data value.
    """
    import rasterio  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(ref_raster_path) as ref:
        meta = ref.meta.copy()
        meta.update({"count": 1, "dtype": dtype, "nodata": nodata})

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(array.astype(dtype), 1)

    logger.info("Wrote array → %s  [shape: %s, dtype: %s]", out_path.name, array.shape, dtype)
