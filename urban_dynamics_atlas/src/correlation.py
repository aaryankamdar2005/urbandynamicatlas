"""
correlation.py
==============
Cross-module spatial correlation analysis for the Urban Dynamics Atlas.

Computes and summarises Pearson correlations between:
  1. LULC urban gain (2013→2023) vs LST change
  2. Imperviousness (% urban) vs Flood risk
  3. Transit accessibility score vs Urban density
  4. UHI intensity vs Flood risk

Outputs correlation_matrix.csv, a 2x2 scatterplot PNG, and text insights.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Zonal statistics extraction
# ---------------------------------------------------------------------------


def extract_zonal_stats(
    raster_path: Path,
    zones_gdf,
    stat: str = "mean",
) -> np.ndarray:
    """Extract a single zonal statistic from a raster for each zone polygon.

    Parameters
    ----------
    raster_path:
        Input raster GeoTIFF.
    zones_gdf:
        GeoDataFrame of zone polygons (any CRS).
    stat:
        Statistic to compute: ``"mean"``, ``"sum"``, ``"median"``, ``"std"``.

    Returns
    -------
    np.ndarray
        1-D array of statistic values, one per zone (NaN for empty zones).
    """
    try:
        from rasterstats import zonal_stats  # type: ignore

        import rasterio  # type: ignore

        with rasterio.open(raster_path) as src:
            raster_crs = src.crs.to_string()

        zones_proj = zones_gdf.to_crs(raster_crs)
        stats = zonal_stats(zones_proj, str(raster_path), stats=[stat], all_touched=True)
        values = np.array([s.get(stat) if s.get(stat) is not None else np.nan for s in stats])
        return values

    except ImportError:
        logger.warning("rasterstats not installed; falling back to manual pixel-in-polygon extraction.")
        return _manual_zonal_stats(raster_path, zones_gdf, stat)


def _manual_zonal_stats(raster_path: Path, zones_gdf, stat: str) -> np.ndarray:
    """Fallback zonal stats without rasterstats."""
    import rasterio  # type: ignore
    from rasterio.mask import mask as rio_mask  # type: ignore
    from shapely.geometry import mapping  # type: ignore

    stat_funcs = {
        "mean": np.nanmean,
        "sum": np.nansum,
        "median": np.nanmedian,
        "std": np.nanstd,
    }
    fn = stat_funcs.get(stat, np.nanmean)
    values = []
    with rasterio.open(raster_path) as src:
        crs = src.crs.to_string()
        zones_proj = zones_gdf.to_crs(crs)
        for _, row in zones_proj.iterrows():
            try:
                masked, _ = rio_mask(src, [mapping(row.geometry)], crop=True, nodata=np.nan)
                data = masked[0].astype("float32")
                values.append(float(fn(data[np.isfinite(data)])))
            except Exception:
                values.append(np.nan)
    return np.array(values)


# ---------------------------------------------------------------------------
# Pearson correlation
# ---------------------------------------------------------------------------


def run_pearsonr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute Pearson r between two arrays after dropping NaN pairs.

    Parameters
    ----------
    x, y:
        1-D arrays of the same length.

    Returns
    -------
    tuple (r, p_value)
    """
    from scipy.stats import pearsonr  # type: ignore

    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        logger.warning("Fewer than 3 valid pairs for Pearson r — returning NaN.")
        return np.nan, np.nan
    r, p = pearsonr(x[valid], y[valid])
    return float(r), float(p)


# ---------------------------------------------------------------------------
# Full cross-module correlation table
# ---------------------------------------------------------------------------


def compute_all_correlations(data_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute the 4 cross-module spatial correlations.

    Parameters
    ----------
    data_dict:
        Dictionary with keys:
          ``"lulc_urban_gain"``   — % urban gain per zone (2013→2023)
          ``"lst_change"``        — mean LST change per zone (°C)
          ``"pct_urban"``         — % impervious per zone
          ``"flood_risk"``        — mean flood risk score per zone
          ``"transit_score"``     — mean accessibility score per zone
          ``"urban_density"``     — population density per zone (or % urban)
          ``"uhi_intensity"``     — mean UHI index per zone

    Returns
    -------
    pd.DataFrame
        Columns: X_var, Y_var, Pearson_r, p_value, Significant, Interpretation.
    """
    pairs = [
        ("lulc_urban_gain", "lst_change", "LULC urban gain (%) vs LST change (°C)"),
        ("pct_urban", "flood_risk", "Imperviousness (%) vs Flood risk score"),
        ("transit_score", "urban_density", "Transit accessibility vs Urban density"),
        ("uhi_intensity", "flood_risk", "UHI intensity vs Flood risk score"),
    ]

    rows = []
    for x_key, y_key, label in pairs:
        x = data_dict.get(x_key, np.array([]))
        y = data_dict.get(y_key, np.array([]))
        r, p = run_pearsonr(x, y)
        rows.append({
            "X_var": x_key,
            "Y_var": y_key,
            "Label": label,
            "Pearson_r": round(r, 4) if np.isfinite(r) else np.nan,
            "p_value": round(p, 6) if np.isfinite(p) else np.nan,
            "Significant": "***" if (np.isfinite(p) and p < 0.001) else
                           "**" if (np.isfinite(p) and p < 0.01) else
                           "*" if (np.isfinite(p) and p < 0.05) else "ns",
            "Interpretation": _interpret_correlation(r, p, label),
        })

    df = pd.DataFrame(rows)
    logger.info("Cross-module correlation table computed (%d pairs).", len(rows))
    return df


def _interpret_correlation(r: float, p: float, label: str) -> str:
    """Generate a one-sentence physical interpretation of a correlation."""
    if not (np.isfinite(r) and np.isfinite(p)):
        return "Insufficient data for interpretation."

    strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
    direction = "positive" if r > 0 else "negative"
    significance = f"(p={p:.3f}, {'significant' if p < 0.05 else 'not significant'})"

    interpretations = {
        "lulc_urban_gain": (
            f"A {strength} {direction} correlation {significance} suggests that zones with greater "
            "urban expansion between 2013 and 2023 experienced larger increases in Land Surface "
            "Temperature, consistent with the urban heat island intensification driven by "
            "impervious surface growth and reduced evapotranspiration."
        ),
        "pct_urban": (
            f"A {strength} {direction} correlation {significance} indicates that higher urban "
            "imperviousness is associated with increased flood risk, because sealed surfaces "
            "reduce infiltration capacity and accelerate surface runoff."
        ),
        "transit_score": (
            f"A {strength} {direction} correlation {significance} between transit accessibility "
            "and urban density points to transit infrastructure being concentrated in denser "
            "urban cores, while peri-urban zones experience service gaps."
        ),
        "uhi_intensity": (
            f"A {strength} {direction} correlation {significance} between UHI intensity and "
            "flood risk reflects the compounding vulnerability of highly impervious urban areas: "
            "they simultaneously generate excess heat (low albedo, low evapotranspiration) and "
            "excess runoff (low infiltration)."
        ),
    }

    for key, text in interpretations.items():
        if key in label.lower().replace(" ", "_") or key in label:
            return text

    return (
        f"A {strength} {direction} correlation {significance} was observed. "
        "Further investigation of spatial drivers is recommended."
    )


# ---------------------------------------------------------------------------
# Scatterplot grid
# ---------------------------------------------------------------------------


def generate_scatterplot_grid(
    data_dict: Dict[str, np.ndarray],
    corr_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Generate a 2×2 scatterplot grid for the four cross-module correlations.

    Parameters
    ----------
    data_dict:
        Same dictionary passed to :func:`compute_all_correlations`.
    corr_df:
        Output of :func:`compute_all_correlations`.
    out_path:
        Output path for the PNG figure.
    """
    import matplotlib.pyplot as plt  # type: ignore
    from scipy.stats import pearsonr  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("lulc_urban_gain", "lst_change", "Urban Gain (%) vs LST Change (°C)"),
        ("pct_urban", "flood_risk", "Imperviousness (%) vs Flood Risk"),
        ("transit_score", "urban_density", "Transit Score vs Urban Density"),
        ("uhi_intensity", "flood_risk", "UHI Intensity vs Flood Risk"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Cross-Module Spatial Correlations", fontsize=16, fontweight="bold")
    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]

    for ax, (xa, ya, title), color in zip(axes.flat, pairs, colors):
        x = data_dict.get(xa, np.array([]))
        y = data_dict.get(ya, np.array([]))
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() >= 2:
            ax.scatter(x[valid], y[valid], alpha=0.6, s=30, color=color, edgecolors="white", lw=0.5)
            m, b = np.polyfit(x[valid], y[valid], 1)
            x_line = np.linspace(x[valid].min(), x[valid].max(), 100)
            ax.plot(x_line, m * x_line + b, color="black", lw=1.5, linestyle="--")

            row = corr_df[corr_df["X_var"] == xa]
            if not row.empty:
                r = row.iloc[0]["Pearson_r"]
                p = row.iloc[0]["p_value"]
                sig = row.iloc[0]["Significant"]
                ax.set_title(f"{title}\nr = {r:.3f}  {sig}", fontsize=10, pad=8)
        else:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, color="gray")
            ax.set_title(title, fontsize=10)

        ax.set_xlabel(xa.replace("_", " ").title(), fontsize=9)
        ax.set_ylabel(ya.replace("_", " ").title(), fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Scatterplot grid saved → %s", out_path.name)


# ---------------------------------------------------------------------------
# Text insights
# ---------------------------------------------------------------------------


def generate_correlation_insights(corr_df: pd.DataFrame) -> List[str]:
    """Return a list of insight paragraphs for significant correlations (p < 0.05).

    Parameters
    ----------
    corr_df:
        Output of :func:`compute_all_correlations`.

    Returns
    -------
    list of str
        One paragraph per significant correlation.
    """
    insights = []
    for _, row in corr_df.iterrows():
        p = row["p_value"]
        if np.isfinite(p) and p < 0.05:
            insights.append(row["Interpretation"])
    if not insights:
        insights.append(
            "No statistically significant spatial correlations were detected at α = 0.05. "
            "This may reflect insufficient spatial variability in the current dataset, "
            "or that the relationships are non-linear — consider Spearman rank correlation as a follow-up."
        )
    return insights
