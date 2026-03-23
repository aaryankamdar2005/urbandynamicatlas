"""
uhi.py
======
Urban Heat Island (UHI) mapping module.

Implements:
  - Landsat Band 10 → Brightness Temperature conversion
  - Emissivity estimation from NDVI
  - Land Surface Temperature (LST) retrieval (single-channel algorithm)
  - UHI index computation (standardised relative to rural mean)
  - Temporal change and zonal statistics
  - NDBI vs LST Pearson correlation
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Landsat 8/9 Collection 2 Level 2 ST_B10 scale/offset
# ST = scale * DN + offset  →  Kelvin
_LS_SCALE = 0.00341802
_LS_OFFSET = 149.0

# Planck radiation constants for single-channel algorithm
_LAMBDA = 10.895e-6  # effective wavelength Band 10 (m)
_RHO = 1.438e-2      # h*c/k (m·K)

# Emissivity constants
_E_BARE = 0.97
_E_VEG = 0.99

# ---------------------------------------------------------------------------
# Brightness Temperature
# ---------------------------------------------------------------------------


def compute_brightness_temperature(
    band10_path: Path,
    scale: float = _LS_SCALE,
    offset: float = _LS_OFFSET,
) -> np.ndarray:
    """Convert Landsat Band 10 DN to brightness temperature in Kelvin.

    Parameters
    ----------
    band10_path:
        Path to Landsat ST_B10 GeoTIFF (Collection 2 Level 2, DN values).
    scale:
        Multiplicative rescaling factor from MTL metadata (default for L8/L9 C2L2).
    offset:
        Additive rescaling factor from MTL metadata.

    Returns
    -------
    np.ndarray
        2-D brightness temperature array in Kelvin.
    """
    import rasterio  # type: ignore

    with rasterio.open(band10_path) as src:
        dn = src.read(1).astype("float32")
        nodata = src.nodata

    if nodata is not None:
        dn[dn == nodata] = np.nan

    bt_kelvin = scale * dn + offset
    logger.info("Brightness temperature computed from %s.", Path(band10_path).name)
    return bt_kelvin


# ---------------------------------------------------------------------------
# Emissivity
# ---------------------------------------------------------------------------


def compute_emissivity_from_ndvi(ndvi_array: np.ndarray) -> np.ndarray:
    """Estimate land-surface emissivity from NDVI using a piecewise model.

    Rules:
      - NDVI < 0.2  → bare soil emissivity = 0.97
      - NDVI > 0.5  → full vegetation emissivity = 0.99
      - 0.2 ≤ NDVI ≤ 0.5  → mixed pixel (fractional vegetation cover)

    Parameters
    ----------
    ndvi_array:
        2-D NDVI array (values in [−1, 1]).

    Returns
    -------
    np.ndarray
        2-D emissivity array.
    """
    ndvi = ndvi_array.astype("float32")
    fvc = ((ndvi - 0.2) / (0.5 - 0.2)) ** 2  # fractional vegetation cover
    fvc = np.clip(fvc, 0.0, 1.0)

    emissivity = np.where(
        ndvi < 0.2,
        _E_BARE,
        np.where(ndvi > 0.5, _E_VEG, _E_BARE + (_E_VEG - _E_BARE) * fvc),
    ).astype("float32")

    emissivity[np.isnan(ndvi)] = np.nan
    logger.info("Emissivity computed from NDVI array (shape: %s).", ndvi.shape)
    return emissivity


# ---------------------------------------------------------------------------
# Land Surface Temperature (single-channel algorithm)
# ---------------------------------------------------------------------------


def compute_lst(
    bt_array: np.ndarray,
    emissivity_array: np.ndarray,
    out_path: Path,
    ref_raster_path: Path,
) -> np.ndarray:
    """Compute Land Surface Temperature (LST) in °C using single-channel algorithm.

    Algorithm:
        LST_K = BT / (1 + (λ * BT / ρ) * ln(ε))
        LST_C = LST_K - 273.15

    Parameters
    ----------
    bt_array:
        2-D brightness temperature array in Kelvin.
    emissivity_array:
        2-D emissivity array (same shape as bt_array).
    out_path:
        Output GeoTIFF path for LST in °C.
    ref_raster_path:
        Reference raster providing CRS and transform for output.

    Returns
    -------
    np.ndarray
        2-D LST array in °C.
    """
    from src.preprocessing import write_array_as_raster  # type: ignore

    bt = bt_array.astype("float64")
    eps = emissivity_array.astype("float64")

    with np.errstate(divide="ignore", invalid="ignore"):
        lst_k = bt / (1 + (_LAMBDA * bt / _RHO) * np.log(eps))
    lst_c = (lst_k - 273.15).astype("float32")

    # Replace inf/nan from log(eps) issues
    lst_c[~np.isfinite(lst_c)] = np.nan

    write_array_as_raster(lst_c, ref_raster_path, out_path, dtype="float32", nodata=-9999.0)
    logger.info("LST computed → %s  [range: %.1f–%.1f °C]", Path(out_path).name,
                float(np.nanmin(lst_c)), float(np.nanmax(lst_c)))
    return lst_c


# ---------------------------------------------------------------------------
# UHI Index
# ---------------------------------------------------------------------------


def compute_uhi_index(
    lst_path: Path,
    lulc_path: Path,
    veg_class_id: int = 3,
    out_path: Path | None = None,
) -> np.ndarray:
    """Compute the UHI index standardised relative to rural (vegetation) LST.

    UHI_index = (LST_pixel - LST_rural_mean) / LST_rural_std

    Parameters
    ----------
    lst_path:
        LST raster in °C.
    lulc_path:
        LULC classified raster (must share same grid as lst_path).
    veg_class_id:
        Class ID representing vegetation (used to define rural reference pixels).
    out_path:
        Optional output path for the UHI index raster.

    Returns
    -------
    np.ndarray
        2-D UHI index array.
    """
    import rasterio  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    with rasterio.open(lst_path) as src:
        lst = src.read(1).astype("float32")
        nodata = src.nodata

    if nodata is not None:
        lst[lst == nodata] = np.nan

    with rasterio.open(lulc_path) as src:
        lulc = src.read(1).astype("int16")
        lulc_nd = int(src.nodata or 0)

    veg_mask = (lulc == veg_class_id) & (lulc != lulc_nd) & np.isfinite(lst)
    rural_mean = float(np.nanmean(lst[veg_mask])) if veg_mask.any() else float(np.nanmean(lst))
    rural_std = float(np.nanstd(lst[veg_mask])) if veg_mask.any() else 1.0
    rural_std = rural_std if rural_std > 0 else 1.0

    uhi = ((lst - rural_mean) / rural_std).astype("float32")

    if out_path is not None:
        write_array_as_raster(uhi, lst_path, out_path, dtype="float32", nodata=-9999.0)
        logger.info("UHI index → %s  [rural mean: %.2f°C, std: %.2f]",
                    Path(out_path).name, rural_mean, rural_std)
    return uhi


# ---------------------------------------------------------------------------
# Thermal change raster
# ---------------------------------------------------------------------------


def compute_thermal_change(
    lst_2013_path: Path,
    lst_2023_path: Path,
    out_path: Path,
) -> None:
    """Compute pixel-wise LST change (2023 − 2013) and write to GeoTIFF.

    Parameters
    ----------
    lst_2013_path:
        LST raster for 2013 in °C.
    lst_2023_path:
        LST raster for 2023 in °C.
    out_path:
        Output difference raster path.
    """
    import rasterio  # type: ignore
    from src.preprocessing import write_array_as_raster  # type: ignore

    with rasterio.open(lst_2013_path) as s13:
        lst13 = s13.read(1).astype("float32")
        nd13 = s13.nodata

    with rasterio.open(lst_2023_path) as s23:
        lst23 = s23.read(1).astype("float32")
        nd23 = s23.nodata

    if nd13 is not None:
        lst13[lst13 == nd13] = np.nan
    if nd23 is not None:
        lst23[lst23 == nd23] = np.nan

    change = lst23 - lst13
    write_array_as_raster(change, lst_2023_path, out_path)
    logger.info("Thermal change raster → %s", Path(out_path).name)


# ---------------------------------------------------------------------------
# Zonal statistics — LST per LULC class
# ---------------------------------------------------------------------------


def compute_uhi_lulc_stats(
    lst_path: Path,
    lulc_path: Path,
    class_names: list[str] | None = None,
    year: int | None = None,
) -> pd.DataFrame:
    """Compute mean LST per LULC class.

    Parameters
    ----------
    lst_path:
        LST raster in °C.
    lulc_path:
        LULC classified raster (same grid).
    class_names:
        Ordered list of class name strings (IDs 1..n).
    year:
        Year label added to the 'Year' column.

    Returns
    -------
    pd.DataFrame
        Columns: Year, Class, Mean_LST_C, Std_LST_C, Pixel_Count.
    """
    import rasterio  # type: ignore

    from src.lulc import CLASS_IDS, CLASS_NAMES  # type: ignore

    names = class_names or CLASS_NAMES

    with rasterio.open(lst_path) as src:
        lst = src.read(1).astype("float32")
        lst[lst == (src.nodata or -9999.0)] = np.nan

    with rasterio.open(lulc_path) as src:
        lulc = src.read(1).astype("int16")
        nd = int(src.nodata or 0)

    rows = []
    for cid, cname in zip(CLASS_IDS[:len(names)], names):
        mask = (lulc == cid) & (lulc != nd) & np.isfinite(lst)
        pts = lst[mask]
        rows.append({
            "Year": year,
            "Class": cname,
            "Mean_LST_C": float(np.nanmean(pts)) if len(pts) else np.nan,
            "Std_LST_C": float(np.nanstd(pts)) if len(pts) else np.nan,
            "Pixel_Count": int(mask.sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# NDBI vs LST correlation
# ---------------------------------------------------------------------------


def compute_ndbi_lst_correlation(
    ndbi_array: np.ndarray, lst_array: np.ndarray
) -> Tuple[float, float]:
    """Compute Pearson r between NDBI and LST, ignoring NaN values.

    Parameters
    ----------
    ndbi_array:
        2-D NDBI array.
    lst_array:
        2-D LST array in °C (same shape).

    Returns
    -------
    tuple (r, p_value)
    """
    from scipy.stats import pearsonr  # type: ignore

    ndbi_flat = ndbi_array.flatten().astype("float64")
    lst_flat = lst_array.flatten().astype("float64")

    valid = np.isfinite(ndbi_flat) & np.isfinite(lst_flat)
    r, p = pearsonr(ndbi_flat[valid], lst_flat[valid])
    logger.info("NDBI–LST Pearson r=%.4f, p=%.4e  (n=%d valid pixels)", r, p, valid.sum())
    return float(r), float(p)
