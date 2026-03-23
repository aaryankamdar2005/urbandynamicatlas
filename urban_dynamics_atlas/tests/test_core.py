"""
test_core.py
============
Unit tests for the Urban Dynamics Atlas core geospatial functions.

Tests cover the four most critical, pure-function utilities:
  - flood.reclassify()
  - flood.weighted_overlay()
  - uhi.compute_lst()  (formula validation)
  - transit.compute_accessibility_score()  (score formula)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tmp_raster(data: np.ndarray, crs: str = "EPSG:32643", res: float = 30.0) -> Path:
    """Write a 2-D NumPy array to a temporary GeoTIFF and return its path."""
    import rasterio  # type: ignore
    from rasterio.transform import from_origin  # type: ignore

    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    path = Path(tmp.name)
    tmp.close()

    transform = from_origin(718000, 2076000, res, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data, 1)
    return path


# ---------------------------------------------------------------------------
# flood.reclassify
# ---------------------------------------------------------------------------


class TestReclassify:
    """Tests for flood.reclassify() — generic break/value mapping."""

    def test_basic_mapping(self):
        from src.flood import reclassify  # type: ignore

        arr = np.array([[0.5, 1.5], [2.5, 3.5]], dtype="float32")
        breaks = [0.0, 1.0, 2.0, 3.0, 4.0]
        values = [1, 2, 3, 4]
        result = reclassify(arr, breaks, values)
        expected = np.array([[1, 2], [3, 4]], dtype="float32")
        np.testing.assert_array_equal(result, expected)

    def test_nan_passthrough(self):
        from src.flood import reclassify  # type: ignore

        arr = np.array([[np.nan, 1.5]], dtype="float32")
        breaks = [0.0, 1.0, 2.0]
        values = [1, 2]
        result = reclassify(arr, breaks, values)
        assert np.isnan(result[0, 0])
        assert result[0, 1] == 2.0

    def test_boundary_inclusion(self):
        """Last interval should include its upper boundary."""
        from src.flood import reclassify  # type: ignore

        arr = np.array([[5.0]], dtype="float32")
        breaks = [0.0, 3.0, 5.0]
        values = [1, 2]
        result = reclassify(arr, breaks, values)
        assert result[0, 0] == 2.0, "Upper boundary should be included in last bin."

    def test_wrong_breaks_raises(self):
        from src.flood import reclassify  # type: ignore

        with pytest.raises(AssertionError):
            reclassify(np.array([1.0]), breaks=[0, 1], values=[1, 2])  # 2 breaks but 2 values (need 3)

    def test_five_class_quantile_range(self):
        from src.flood import reclassify  # type: ignore

        arr = np.arange(100, dtype="float32").reshape(10, 10)
        breaks = [0.0, 20.0, 40.0, 60.0, 80.0, 100.1]
        values = [1, 2, 3, 4, 5]
        result = reclassify(arr, breaks, values)
        assert result.min() == 1.0
        assert result.max() == 5.0


# ---------------------------------------------------------------------------
# flood.weighted_overlay
# ---------------------------------------------------------------------------


class TestWeightedOverlay:
    """Tests for flood.weighted_overlay()."""

    def test_unit_weight_sum(self):
        """Sum of weights == 1 → output in input value range."""
        from src.flood import weighted_overlay  # type: ignore

        ones = np.ones((4, 4), dtype="float32")
        threes = np.full((4, 4), 3.0, dtype="float32")
        fives = np.full((4, 4), 5.0, dtype="float32")

        # 0.25 * 1 + 0.50 * 3 + 0.25 * 5 = 0.25 + 1.50 + 1.25 = 3.0
        result = weighted_overlay([ones, threes, fives], [0.25, 0.50, 0.25])
        np.testing.assert_allclose(result, 3.0, rtol=1e-5)

    def test_non_unit_weights_normalised(self):
        """Weights that don't sum to 1 are normalised internally."""
        from src.flood import weighted_overlay  # type: ignore

        twos = np.full((3, 3), 2.0, dtype="float32")
        result = weighted_overlay([twos, twos], [2.0, 2.0])
        np.testing.assert_allclose(result, 2.0, rtol=1e-5)

    def test_output_shape(self):
        from src.flood import weighted_overlay  # type: ignore

        arr = np.random.rand(10, 10).astype("float32")
        result = weighted_overlay([arr, arr], [0.5, 0.5])
        assert result.shape == (10, 10)

    def test_single_factor(self):
        from src.flood import weighted_overlay  # type: ignore

        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
        result = weighted_overlay([arr], [1.0])
        np.testing.assert_allclose(result, arr, rtol=1e-5)


# ---------------------------------------------------------------------------
# uhi.compute_lst  (formula validation)
# ---------------------------------------------------------------------------


class TestComputeLST:
    """Tests for uhi.compute_lst() — validates the single-channel formula."""

    def _make_bt_emissivity_rasters(self, bt_val: float, eps_val: float):
        """Helper to create simple synthetic arrays."""
        bt = np.full((5, 5), bt_val, dtype="float32")
        eps = np.full((5, 5), eps_val, dtype="float32")
        return bt, eps

    def test_known_values(self, tmp_path):
        """For BT=310K, eps=0.97 → LST should be approximately 37–38°C."""
        from src.uhi import _LAMBDA, _RHO, compute_lst  # type: ignore

        bt_val, eps_val = 310.0, 0.97
        bt, eps = self._make_bt_emissivity_rasters(bt_val, eps_val)

        ref_path = _make_tmp_raster(bt)
        out_path = tmp_path / "lst.tif"
        result = compute_lst(bt, eps, out_path, ref_path)

        # Manual calculation
        expected_k = bt_val / (1 + (_LAMBDA * bt_val / _RHO) * np.log(eps_val))
        expected_c = expected_k - 273.15
        np.testing.assert_allclose(result[0, 0], expected_c, rtol=1e-3)

    def test_kelvin_to_celsius_conversion(self, tmp_path):
        """LST output must be in Celsius (values around 0–60 for normal land temps)."""
        from src.uhi import compute_lst  # type: ignore

        bt = np.full((4, 4), 295.0, dtype="float32")
        eps = np.full((4, 4), 0.99, dtype="float32")
        ref_path = _make_tmp_raster(bt)
        out_path = tmp_path / "lst_c.tif"
        result = compute_lst(bt, eps, out_path, ref_path)
        # 295K ≈ 22°C — result must be near 22°C
        assert 10 < float(np.nanmean(result)) < 35, "LST should be in Celsius, not Kelvin."

    def test_output_raster_written(self, tmp_path):
        """Output GeoTIFF must be created at the specified path."""
        from src.uhi import compute_lst  # type: ignore

        bt = np.full((4, 4), 300.0, dtype="float32")
        eps = np.full((4, 4), 0.98, dtype="float32")
        ref_path = _make_tmp_raster(bt)
        out_path = tmp_path / "lst_out.tif"
        compute_lst(bt, eps, out_path, ref_path)
        assert out_path.exists(), "Output raster was not written."


# ---------------------------------------------------------------------------
# transit.compute_accessibility_score (formula validation)
# ---------------------------------------------------------------------------


class TestComputeAccessibilityScore:
    """Tests for transit.compute_accessibility_score() — score = 1/(dist+1)."""

    def test_stop_cell_is_maximum(self, tmp_path):
        """The grid cell containing a transit stop should have the highest score (= 1.0)."""
        import geopandas as gpd  # type: ignore
        from shapely.geometry import Point  # type: ignore

        from src.transit import compute_accessibility_score  # type: ignore

        # Create a small 10×10 raster in EPSG:32643
        ref_data = np.zeros((10, 10), dtype="float32")
        ref_path = _make_tmp_raster(ref_data)

        import rasterio  # type: ignore

        with rasterio.open(ref_path) as src:
            transform = src.transform
            crs = src.crs.to_string()
            # Get centre of top-left cell
            x_centre = transform.c + transform.a / 2
            y_centre = transform.f + transform.e / 2

        stop = gpd.GeoDataFrame({"geometry": [Point(x_centre, y_centre)]}, crs=crs)

        out_path = tmp_path / "score.tif"
        score = compute_accessibility_score(stop, ref_path, out_path)

        # Score at stop location should be 1.0 (distance = 0)
        assert score[0, 0] == pytest.approx(1.0, rel=1e-3), \
            "Score at stop location must equal 1.0."

    def test_score_decreases_with_distance(self, tmp_path):
        """Score should decrease strictly as distance from stop increases."""
        import geopandas as gpd  # type: ignore
        from shapely.geometry import Point  # type: ignore

        from src.transit import compute_accessibility_score  # type: ignore

        ref_data = np.zeros((1, 20), dtype="float32")
        ref_path = _make_tmp_raster(ref_data, res=30.0)

        import rasterio  # type: ignore

        with rasterio.open(ref_path) as src:
            transform = src.transform
            crs = src.crs.to_string()
            x0 = transform.c + transform.a / 2
            y0 = transform.f + transform.e / 2

        stop = gpd.GeoDataFrame({"geometry": [Point(x0, y0)]}, crs=crs)
        score = compute_accessibility_score(stop, ref_path)

        # Score row should be monotonically non-increasing (left to right from stop at col 0)
        row = score[0]
        assert all(row[i] >= row[i + 1] for i in range(len(row) - 1)), \
            "Accessibility score must decrease as distance from stop increases."

    def test_no_stops_all_low(self, tmp_path):
        """With no stops, all scores should be very close to 0 (large distances)."""
        import geopandas as gpd  # type: ignore

        from src.transit import compute_accessibility_score  # type: ignore

        ref_data = np.zeros((5, 5), dtype="float32")
        ref_path = _make_tmp_raster(ref_data)
        empty_stops = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:32643")

        score = compute_accessibility_score(empty_stops, ref_path)
        # All cells have large distance → all scores near 0
        assert float(np.max(score)) < 0.1, "With no stops, max score should be nearly 0."

    def test_output_raster_written(self, tmp_path):
        import geopandas as gpd  # type: ignore
        from shapely.geometry import Point  # type: ignore

        from src.transit import compute_accessibility_score  # type: ignore

        ref_data = np.zeros((4, 4), dtype="float32")
        ref_path = _make_tmp_raster(ref_data)
        stop = gpd.GeoDataFrame({"geometry": [Point(718015, 2075985)]}, crs="EPSG:32643")
        out_path = tmp_path / "access.tif"
        compute_accessibility_score(stop, ref_path, out_path)
        assert out_path.exists(), "Accessibility score raster was not written."
